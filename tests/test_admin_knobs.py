"""/admin/knobs: whitelist GET shape, POST validation codes, and proof that
a hot POST mutates the declared module global. CPU-only TestClient."""

import sys
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from common import auth, model
from endpoints.admin.knobs import KNOBS, router

FROZEN = ("GS_HYB", "GS_MTP_UNION", "REPLAY_MAX", "EXL3_LOOPED_QWEN_PASSES")


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(auth, "DISABLE_AUTH", True)
    monkeypatch.setattr(model, "container", None)

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _fake_module(monkeypatch, name, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_get_lists_the_whitelist_shape(client):
    knobs = client.get("/admin/knobs").json()["knobs"]

    assert set(knobs) == set(KNOBS)
    assert knobs["GS_UNION"]["hot"] is True
    assert knobs["EXL3_REPLAY_HYST"]["hot"] is True
    assert knobs["EXL3_SD_FASTSYNC"]["scope"] == "engine"
    for name in FROZEN:
        assert knobs[name]["hot"] is False
    for info in knobs.values():
        assert set(info) == {"value", "hot", "scope"}


def test_get_reports_the_live_hot_value(client, monkeypatch):
    _fake_module(monkeypatch, "backends.exllamav3.global_store", _UNION_MODE="auto")

    knobs = client.get("/admin/knobs").json()["knobs"]

    assert knobs["GS_UNION"]["value"] == "auto"


def test_post_sets_a_hot_server_global(client, monkeypatch):
    fake = _fake_module(monkeypatch, "backends.exllamav3.global_store", _UNION_MODE="off")

    response = client.post("/admin/knobs", json={"name": "GS_UNION", "value": "on"})

    assert response.status_code == 200
    assert response.json()["value"] == "on"
    assert fake._UNION_MODE == "on"


def test_post_sets_a_hot_engine_global(client, monkeypatch):
    fake = _fake_module(monkeypatch, "exllamav3.generator.generator", _SD_FASTSYNC=True)

    response = client.post("/admin/knobs", json={"name": "EXL3_SD_FASTSYNC", "value": False})

    assert response.status_code == 200
    assert fake._SD_FASTSYNC is False


def test_post_unknown_name_is_400(client):
    response = client.post("/admin/knobs", json={"name": "GS_NOT_A_KNOB", "value": "on"})

    assert response.status_code == 400


def test_post_frozen_knob_is_409(client):
    for name in FROZEN:
        response = client.post("/admin/knobs", json={"name": name, "value": 1})
        assert response.status_code == 409, name


def test_post_bad_type_or_choice_is_400(client, monkeypatch):
    _fake_module(monkeypatch, "backends.exllamav3.global_store", _UNION_MODE="off")
    fake = _fake_module(monkeypatch, "exllamav3.generator.generator", _REPLAY_HYST=False)

    assert client.post("/admin/knobs", json={"name": "GS_UNION", "value": "sideways"}).status_code == 400
    assert client.post("/admin/knobs", json={"name": "GS_UNION", "value": True}).status_code == 400
    assert client.post("/admin/knobs", json={"name": "EXL3_REPLAY_HYST", "value": 1}).status_code == 400
    assert fake._REPLAY_HYST is False
