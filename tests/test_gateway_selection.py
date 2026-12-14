"""Tests for how PlejdMesh picks which Plejd node to use as BLE gateway.

Background: when the gateway connection drops, the old logic tried every
known node in order of the highest RSSI *ever* seen, 20-90 s per node, which
made a full reconnect cycle take ~45 minutes. These tests pin down the new
behaviour: remember the last working gateway, rank the rest by current
signal, skip nodes not heard recently and cap the attempts per cycle.
"""

import asyncio
from datetime import datetime, timedelta

import pytest
from bleak import BleakError

import pyplejd.ble as ble
from pyplejd.ble import MeshDevice, PlejdMesh


class FakeBLEDevice:
    def __init__(self, address):
        self.address = address


class Node(MeshDevice):
    def __init__(self, address, connectable=True):
        self.BLEaddress = address
        self.connectable = connectable
        self.is_gateway = False
        self.rssi = None
        self.last_seen = None
        self.bleDevice = None

    def update(self):
        pass


class FakeManager:
    def __init__(self):
        self.connected_states = []

    def connect_callback(self, connected):
        self.connected_states.append(connected)


NOW = datetime.now()


def make_mesh(*nodes):
    mesh = PlejdMesh(FakeManager())
    for node in nodes:
        mesh.expect_device(node)
    return mesh


def seen(node, rssi, ago=timedelta(seconds=10)):
    node.see(rssi, FakeBLEDevice(node.BLEaddress))
    node.last_seen = NOW - ago
    return node


def addresses(nodes):
    return [n.BLEaddress for n in nodes]


def test_candidates_ranked_by_latest_rssi_not_historic_max():
    a = seen(Node("AA"), -50)
    seen(a, -95)  # used to be strong, now weak
    b = seen(Node("BB"), -70)
    mesh = make_mesh(a, b)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["BB", "AA"]


def test_previous_gateway_is_tried_first_even_if_weaker_and_not_heard_recently():
    # A connected gateway stops advertising, so it will look stale.
    gw = seen(Node("GW"), -90, ago=timedelta(hours=2))
    strong = seen(Node("ST"), -50)
    mesh = make_mesh(gw, strong)
    mesh.preferred_gateway = "GW"

    assert addresses(mesh._connect_candidates(now=NOW)) == ["GW", "ST"]


def test_nodes_not_heard_recently_are_skipped():
    fresh = seen(Node("FR"), -90)
    stale = seen(Node("SL"), -40, ago=timedelta(hours=1))
    mesh = make_mesh(fresh, stale)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["FR"]


def test_falls_back_to_most_recently_heard_when_nothing_is_fresh():
    older = seen(Node("OL"), -60, ago=timedelta(hours=3))
    newer = seen(Node("NE"), -80, ago=timedelta(hours=1))
    mesh = make_mesh(older, newer)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["NE", "OL"]


def test_candidates_are_capped_per_cycle():
    nodes = [seen(Node(f"N{i}"), -50 - i) for i in range(10)]
    mesh = make_mesh(*nodes)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["N0", "N1", "N2"]


def test_recently_failed_nodes_are_ranked_last():
    # Strong signal but keeps failing: give the others a chance next cycle.
    a = seen(Node("AA"), -50)
    b = seen(Node("BB"), -60)
    c = seen(Node("CC"), -70)
    a.last_failed = NOW - timedelta(minutes=1)
    mesh = make_mesh(a, b, c)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["BB", "CC", "AA"]


def test_old_failures_are_forgotten():
    a = seen(Node("AA"), -50)
    b = seen(Node("BB"), -60)
    a.last_failed = NOW - timedelta(hours=1)
    mesh = make_mesh(a, b)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["AA", "BB"]


def test_preferred_gateway_stays_first_after_a_failure():
    # Transient errors (e.g. GATT 133) are common on a good gateway.
    gw = seen(Node("GW"), -80)
    other = seen(Node("OT"), -50)
    gw.last_failed = NOW - timedelta(minutes=1)
    mesh = make_mesh(gw, other)
    mesh.preferred_gateway = "GW"

    assert addresses(mesh._connect_candidates(now=NOW)) == ["GW", "OT"]


def test_unconnectable_and_never_seen_nodes_are_excluded():
    blocked = seen(Node("BL", connectable=False), -40)
    never = Node("NV")
    ok = seen(Node("OK"), -80)
    mesh = make_mesh(blocked, never, ok)

    assert addresses(mesh._connect_candidates(now=NOW)) == ["OK"]


class FakeClient:
    async def disconnect(self):
        pass

    async def start_notify(self, *args):
        pass

    async def set_connection_params(self, **kwargs):
        pass

    async def write_gatt_char(self, *args, **kwargs):
        pass


async def test_successful_connect_remembers_gateway(monkeypatch):
    a = seen(Node("AA"), -50)
    b = seen(Node("BB"), -60)
    mesh = make_mesh(a, b)

    async def fake_establish(client_cls, device, *args, **kwargs):
        if device.address == "AA":
            raise BleakError("out of range")
        return FakeClient()

    async def fake_auth(client):
        return True

    monkeypatch.setattr(ble, "establish_connection", fake_establish)
    monkeypatch.setattr(mesh, "_authenticate", fake_auth)

    assert await mesh.connect()
    assert mesh.preferred_gateway == "BB"


async def test_failed_cycle_stops_after_capped_attempts(monkeypatch):
    nodes = [seen(Node(f"N{i}"), -50 - i) for i in range(10)]
    mesh = make_mesh(*nodes)
    attempts = []

    async def fake_establish(client_cls, device, *args, **kwargs):
        attempts.append(device.address)
        raise BleakError("timeout")

    monkeypatch.setattr(ble, "establish_connection", fake_establish)

    assert not await mesh.connect()
    assert attempts == ["N0", "N1", "N2"]


async def test_consecutive_failed_cycles_try_different_nodes(monkeypatch):
    nodes = [seen(Node(f"N{i}"), -50 - i) for i in range(6)]
    mesh = make_mesh(*nodes)
    attempts = []

    async def fake_establish(client_cls, device, *args, **kwargs):
        attempts.append(device.address)
        raise BleakError("timeout")

    monkeypatch.setattr(ble, "establish_connection", fake_establish)

    assert not await mesh.connect()
    assert not await mesh.connect()
    assert attempts == ["N0", "N1", "N2", "N3", "N4", "N5"]


async def test_failed_authentication_counts_as_failure(monkeypatch):
    nodes = [seen(Node(f"N{i}"), -50 - i) for i in range(6)]
    mesh = make_mesh(*nodes)
    attempts = []

    async def fake_establish(client_cls, device, *args, **kwargs):
        attempts.append(device.address)
        return FakeClient()

    async def fake_auth(client):
        return False

    monkeypatch.setattr(ble, "establish_connection", fake_establish)
    monkeypatch.setattr(mesh, "_authenticate", fake_auth)

    assert not await mesh.connect()
    assert not await mesh.connect()
    assert attempts == ["N0", "N1", "N2", "N3", "N4", "N5"]


async def test_ping_does_not_queue_behind_running_connect(monkeypatch):
    mesh = make_mesh(seen(Node("AA"), -50))
    calls = []

    async def fake_connect():
        calls.append(1)
        return False

    monkeypatch.setattr(mesh, "connect", fake_connect)

    async with mesh._ble_lock:
        result = await asyncio.wait_for(mesh.ping(), timeout=1)

    assert result is False
    assert calls == []


class CountingNode(Node):
    def __init__(self, address):
        super().__init__(address)
        self.updates = 0

    def update(self):
        self.updates += 1


def test_refresh_marks_node_as_heard_without_notifying_listeners():
    # Refreshing every node on every ping must not write new sensor states.
    node = CountingNode("AABBCCDDEEFF")
    mesh = make_mesh(node)

    mesh.refresh_device(FakeBLEDevice("AA:BB:CC:DD:EE:FF"), -70)

    assert node.last_rssi == -70
    assert node.bleDevice is not None
    assert node.last_seen is not None
    assert node.updates == 0
    assert addresses(mesh._connect_candidates()) == ["AABBCCDDEEFF"]


def test_refresh_ignores_unknown_devices():
    mesh = make_mesh(Node("AABBCCDDEEFF"))

    mesh.refresh_device(FakeBLEDevice("11:22:33:44:55:66"), -40)

    assert mesh._connect_candidates() == []
