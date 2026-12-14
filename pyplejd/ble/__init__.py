import asyncio
import binascii
import logging
import os
from datetime import datetime, timedelta
from typing import Callable
import time

from bleak import BleakClient, BleakError
from bleak.backends.device import BLEDevice
from bleak_retry_connector import BleakClientWithServiceCache, establish_connection

from .crypto import auth_response, encrypt_decrypt
from . import ble_characteristics as gatt
from . import payload_encode
from .lastdata import LastData, MiniPkg
from .lightlevel import parse_lightlevels, LightLevel
from .ble_characteristics import PLEJD_SERVICE
from .debug import rec_log

_LOGGER = logging.getLogger(__name__)
_CONNECTION_LOG = logging.getLogger("pyplejd.ble.connection")


class MeshDevice:
    BLEaddress: str
    connectable: bool
    last_seen: datetime = None
    rssi: int = None  # Highest RSSI ever seen (shown in the RSSI sensor)
    last_rssi: int = None  # RSSI of the latest advertisement
    last_failed: datetime = None  # Last failed attempt to use it as gateway
    bleDevice: BLEDevice = None
    is_gateway: bool = False

    def see(self, rssi, bleDevice: BLEDevice) -> bool:
        # Returns true if first seen
        first_seen = self.rssi is None
        self.bleDevice = bleDevice
        self.last_seen = datetime.now()
        self.last_rssi = rssi
        self.rssi = rssi if first_seen else max(self.rssi, rssi)
        return not first_seen

    def heard(self, rssi, bleDevice: BLEDevice):
        # Like see(), but only for gateway selection: no listeners are
        # notified, so it is cheap to call for every node on every ping.
        self.bleDevice = bleDevice
        self.last_seen = datetime.now()
        self.last_rssi = rssi

    def update():
        pass


def normalize_address(addr: str) -> str:
    return addr.replace(":", "").upper()


class PlejdMesh:
    # Each failed connection attempt can take 20-90 s, so trying every node
    # in the mesh made a single reconnect cycle take ~45 minutes. Only try
    # the best few candidates per cycle; the next ping retries soon anyway.
    MAX_CONNECT_CANDIDATES = 3
    # Nodes not heard from within this window are probably out of range.
    CANDIDATE_MAX_AGE = timedelta(minutes=10)
    # Nodes that failed within this window go to the back of the queue, so
    # consecutive cycles try different nodes instead of the same three.
    FAILURE_PENALTY = timedelta(minutes=15)

    def __init__(self, manager):
        self.manager = manager
        self._mesh_devices: dict[str, MeshDevice] = {}
        self._gateway_node = None
        self._crypto_key: bytearray = None
        self._client: BleakClient = None
        # BLE address of the last node we successfully used as gateway.
        # Plejd devices don't move, so it is the best first guess.
        self.preferred_gateway: str = None

        self._ble_lock = asyncio.Lock()

    @property
    def connected(self):
        return self._client is not None

    def expect_device(self, node: MeshDevice = None):
        self._mesh_devices[node.BLEaddress] = node

    def see_device(self, node: BLEDevice, rssi: int) -> bool:
        _CONNECTION_LOG.debug(f"Saw device {node} (rssi: {rssi})")
        addr = normalize_address(node.address)
        if hw := self._mesh_devices.get(addr):
            return hw.see(rssi, node)
        return False

    def refresh_device(self, node: BLEDevice, rssi: int):
        """Mark a node as currently reachable, without notifying listeners."""
        if hw := self._mesh_devices.get(normalize_address(node.address)):
            hw.heard(rssi, node)

    def set_key(self, key: str):
        self._crypto_key = key

    async def disconnect(self):
        if not self._client:
            return False
        try:
            await self._client.stop_notify(gatt.PLEJD_LASTDATA)
            await self._client.stop_notify(gatt.PLEJD_LIGHTLEVEL)
            await self._client.disconnect()
        except BleakError:
            pass
        self._client = None
        self.manager.connect_callback(False)

    def _connect_candidates(self, now: datetime = None) -> list[MeshDevice]:
        """Nodes to try as gateway, best first, capped per cycle.

        The previous gateway always goes first: a connected node stops
        advertising, so it would otherwise look stale. The rest are nodes
        heard recently, ranked by their latest RSSI. If none were heard
        recently, fall back to the most recently heard ones.
        """
        now = now or datetime.now()
        seen = [
            n
            for n in self._mesh_devices.values()
            if n.connectable and n.bleDevice is not None and n.last_seen
        ]

        preferred = [n for n in seen if n.BLEaddress == self.preferred_gateway]
        others = [n for n in seen if n.BLEaddress != self.preferred_gateway]

        fresh = [n for n in others if now - n.last_seen <= self.CANDIDATE_MAX_AGE]
        if fresh:
            ranked = sorted(fresh, key=lambda n: n.last_rssi, reverse=True)
        else:
            ranked = sorted(others, key=lambda n: n.last_seen, reverse=True)

        def failed_recently(n):
            return bool(n.last_failed and now - n.last_failed <= self.FAILURE_PENALTY)

        # Stable sort: keeps the RSSI order within each group
        ranked.sort(key=failed_recently)

        return (preferred + ranked)[: self.MAX_CONNECT_CANDIDATES]

    async def connect(self):
        if self.connected:
            return True
        _CONNECTION_LOG.debug("Trying to connect to BLE mesh")

        def _disconnect(reason):
            _CONNECTION_LOG.debug("Disconected from BLE mesh (%s)", reason)
            self._client = None
            if self._gateway_node:
                self._gateway_node.is_gateway = False
                self._gateway_node.update()
                self._gateway_node = None
            self.manager.connect_callback(False)

        candidates = self._connect_candidates()
        if not candidates:
            return False
        _CONNECTION_LOG.debug(
            "Connection candidates: %s",
            [(n.BLEaddress, n.last_rssi) for n in candidates],
        )
        client = None
        for node in candidates:
            try:
                _CONNECTION_LOG.debug(
                    "Attempting to connect to %s (rssi %s)",
                    node.BLEaddress,
                    node.last_rssi,
                )
                client = await establish_connection(
                    BleakClientWithServiceCache,
                    node.bleDevice,
                    "plejd",
                    _disconnect,
                    max_attempts=1,
                )

                if not await self._authenticate(client):
                    node.last_failed = datetime.now()
                    await client.disconnect()
                    continue

                # Widen the BLE connection interval to give the Plejd device
                # enough radio time for mesh operation.
                #
                # Plejd mesh shares the Nordic nRF radio with BLE via the
                # SoftDevice timeslot API. The mesh stack only gets radio
                # timeslots between BLE connection events, so a tight
                # connection interval (e.g. 7.5-15ms as used by ESPHome BLE
                # proxy) leaves almost no time for mesh broadcasts, causing
                # commands to never propagate beyond the connected gateway.
                #
                # Plejd firmware requests 20-40ms (16-32 units of 1.25ms).
                # BleakClientWithServiceCache.set_connection_params() sends a
                # protobuf message via aioesphomeapi that calls
                # esp_ble_gap_update_conn_params() on the ESP32.
                try:
                    await client.set_connection_params(
                        min_interval=16,  # 20ms (units: 1.25ms)
                        max_interval=32,  # 40ms
                        latency=0,
                        timeout=600,      # 6000ms supervision timeout
                    )
                    _CONNECTION_LOG.debug(
                        "Set connection params to 20-40ms for mesh timeslots"
                    )
                except Exception as e:
                    _CONNECTION_LOG.warning(
                        "Could not set connection params (non-fatal): %s", e
                    )

                self._gateway_node = node
                self.preferred_gateway = node.BLEaddress
                node.is_gateway = True
                self._gateway_node.update()
                break

            except (BleakError, asyncio.TimeoutError) as e:
                node.last_failed = datetime.now()
                _CONNECTION_LOG.warning(
                    "Failed to connect to %s: %s", node.BLEaddress, str(e)
                )

        else:
            _CONNECTION_LOG.warning(
                "Failed to connect to plejd mesh - tried %s",
                [n.BLEaddress for n in candidates],
            )
            return False

        async def _lastdata_listener(_arg, lastdata: bytearray):

            data = encrypt_decrypt(
                self._crypto_key, self._gateway_node.BLEaddress, lastdata
            )

            ld = LastData(data)
            rec_log(f"lastdata {ld}")
            await self.manager.lastdata_callback(ld)

            if ld.command == LastData.CMD_EVENT_FIRED:
                await self.poll_buttons()

        async def _lightlevel_listener(_, lightlevel: bytearray):
            rec_log(f"lightlevel {lightlevel}")
            await self.manager.lightlevel_callback(parse_lightlevels(lightlevel))

        await client.start_notify(gatt.PLEJD_LASTDATA, _lastdata_listener)
        await client.start_notify(gatt.PLEJD_LIGHTLEVEL, _lightlevel_listener)
        self._client = client

        self.manager.connect_callback(True)

        await self.poll()
        return True

    async def poll(self):
        client = self._client
        if client is None:
            return
        _LOGGER.debug("Polling mesh for current state")
        await client.write_gatt_char(gatt.PLEJD_LIGHTLEVEL, b"\x01", response=True)

    async def poll_buttons(self):
        await self.write(LastData(command=LastData.CMD_EVENT_PREPARE).hex)

    async def ping(self):
        # Pings are triggered by a timer and by BLE advertisements. If a
        # connect or write is already running, don't queue up behind it.
        if self._ble_lock.locked():
            return self.connected
        retval = False
        async with self._ble_lock:
            if not await self.connect():
                return False
            if await self._ping(self._client):
                await self.poll()
                retval = True
            else:
                await self.disconnect()
        if retval:
            await self.poll_buttons()
        return retval

    async def poll_time(self, address: int):
        client = self._client
        if client is None:
            return False
        payloads = payload_encode.request_time(self, address)
        await self.write(payloads)

        retval = await client.read_gatt_char(gatt.PLEJD_LASTDATA)
        data = encrypt_decrypt(self._crypto_key, self._gateway_node.BLEaddress, retval)
        ts = int.from_bytes(data[5:9], "little")
        dt = datetime.fromtimestamp(ts)

        now = datetime.now() + timedelta(seconds=3600 * time.daylight)
        if abs(dt - now) > timedelta(seconds=60):
            _LOGGER.debug(f"Device {address} repported the wrong time {dt} ({now=})")
            return True
        return False

    async def broadcast_time(self):
        payloads = payload_encode.set_time(self)
        await self.write(payloads)

    async def write(self, *payloads: list[str]):
        if self._gateway_node is None:
            return False
        pl = [
            encrypt_decrypt(
                self._crypto_key,
                self._gateway_node.BLEaddress,
                binascii.a2b_hex(payload.replace(" ", "")),
            )
            for payload in payloads
        ]
        _LOGGER.debug(f"Write: {payloads}")
        await self._write(pl)

    async def _write(self, payloads):
        client = self._client
        if client is None:
            return False
        try:
            async with self._ble_lock:
                for payload in payloads:
                    _LOGGER.debug("Writing to plejd mesh: %s", payload.hex())
                    await self._client.write_gatt_char(
                        gatt.PLEJD_DATA, payload, response=True
                    )
        except (BleakError, asyncio.TimeoutError) as e:
            _LOGGER.warning("Writing to plejd mesh failed: %s", str(e))
            return False
        return True

    async def _ping(self, client):
        if client is None:
            return False
        try:
            ping = bytearray(os.urandom(1))
            _LOGGER.debug("Ping(%s)", int.from_bytes(ping, "little"))
            await client.write_gatt_char(gatt.PLEJD_PING, ping, response=True)
            pong = await client.read_gatt_char(gatt.PLEJD_PING)
            _LOGGER.debug("Pong(%s)", int.from_bytes(pong, "little"))
            if (ping[0] + 1) & 0xFF == pong[0]:
                return True
        except (BleakError, asyncio.TimeoutError) as e:
            _LOGGER.warning("Plejd mesh keepalive signal failed: %s", str(e))
        return False

    async def _authenticate(self, client: BleakClient):
        if client is None:
            return False
        try:
            _CONNECTION_LOG.debug("Authenticating with plejd mesh")
            await client.write_gatt_char(gatt.PLEJD_AUTH, b"\0x00", response=True)
            challenge = await client.read_gatt_char(gatt.PLEJD_AUTH)
            response = auth_response(self._crypto_key, challenge)
            await client.write_gatt_char(gatt.PLEJD_AUTH, response, response=True)
            if not await self._ping(client):
                _CONNECTION_LOG.debug("Authentication failed!")
                return False
            _CONNECTION_LOG.debug("Authentication successful")
            return True
        except (BleakError, asyncio.TimeoutError) as e:
            _CONNECTION_LOG.warning("Plejd mesh authentication failed: %s", str(e))
        return False
