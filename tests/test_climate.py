"""Tests for the Tornado AC climate component."""

import contextlib
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.climate import (
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.components.climate.const import SWING_OFF, SWING_ON
from homeassistant.const import (
    ATTR_TEMPERATURE,
    UnitOfTemperature,
)
from homeassistant.core import HomeAssistant

from custom_components.tornado.climate import (
    DOMAIN,
    AuxCloudDataUpdateCoordinator,
    TornadoClimateEntity,
    async_setup_entry,
)

# Constants for temperature values
MIN_TEMP = 16
MAX_TEMP = 32
CURRENT_TEMP = 27.0
TARGET_TEMP = 25.0
PARTIAL_TEMP_RAW = 230
PARTIAL_TARGET_TEMP = 23.0

MOCK_DEVICE = {
    "endpointId": "test_device_id",
    "friendlyName": "Test AC",
    "params": {
        "pwr": 1,
        "ac_mode": 0,  # COOL mode (updated mapping)
        "ac_mark": 1,  # Low fan
        "temp": 250,  # 25.0°C
        "envtemp": 270,  # 27.0°C
        "ac_vdir": 1,
        "ac_hdir": 0,
    },
}


@pytest.fixture
def mock_api() -> MagicMock:
    """Create a mock AuxCloud API."""
    api = MagicMock()
    api.get_devices = AsyncMock(return_value=[MOCK_DEVICE])
    api.set_device_params = AsyncMock()
    return api


@pytest.fixture
async def coordinator(
    hass: HomeAssistant, mock_api: MagicMock
) -> AuxCloudDataUpdateCoordinator:
    """Create a mocked coordinator."""
    coordinator = AuxCloudDataUpdateCoordinator(hass, mock_api)
    coordinator.data = {MOCK_DEVICE["endpointId"]: MOCK_DEVICE}
    await coordinator.async_refresh()  # Ensure initial data is set
    return coordinator


@pytest.fixture
async def entity(
    hass: HomeAssistant, coordinator: AuxCloudDataUpdateCoordinator
) -> TornadoClimateEntity:
    """Create a mocked climate entity."""
    entity = TornadoClimateEntity(hass, coordinator, MOCK_DEVICE)
    entity.entity_id = "climate.test_ac"
    entity.hass = hass
    # Ensure the entity registers with the coordinator
    await entity.async_added_to_hass()
    return entity


async def test_climate_entity_initialization(entity: TornadoClimateEntity) -> None:
    """Test climate entity initialization."""
    assert entity.unique_id == "test_device_id_climate"
    assert entity.name == "Tornado AC Test AC"
    assert entity.supported_features == (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.FAN_MODE
        | ClimateEntityFeature.SWING_MODE
        | ClimateEntityFeature.SWING_HORIZONTAL_MODE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )
    assert entity.temperature_unit == UnitOfTemperature.CELSIUS
    assert entity.min_temp == MIN_TEMP
    assert entity.max_temp == MAX_TEMP
    assert entity.swing_modes == [SWING_OFF, SWING_ON]
    assert entity.swing_horizontal_modes == [SWING_OFF, SWING_ON]


async def test_climate_update(entity: TornadoClimateEntity) -> None:
    """Test climate entity state updates."""
    entity._handle_coordinator_update()

    assert entity.hvac_mode == HVACMode.COOL
    assert entity.hvac_action == HVACAction.COOLING
    assert entity.fan_mode == "low"
    assert entity.target_temperature == TARGET_TEMP
    assert entity.current_temperature == CURRENT_TEMP
    assert entity.swing_mode == SWING_ON
    assert entity.swing_horizontal_mode == SWING_OFF
    assert entity.available is True


async def test_entity_does_not_poll(entity: TornadoClimateEntity) -> None:
    """Test that coordinator updates are the only refresh path."""
    assert entity.should_poll is False


async def test_setup_uses_coordinator_data_without_second_device_request(
    hass: HomeAssistant,
) -> None:
    """Set up entities from the coordinator's initial refresh."""
    client = MagicMock()
    client.loginsession = "test_session"
    client.get_devices = AsyncMock(return_value=[MOCK_DEVICE])
    entry = MagicMock(entry_id="test_entry")
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = {"client": client}
    async_add_entities = MagicMock()

    await async_setup_entry(hass, entry, async_add_entities)

    client.get_devices.assert_awaited_once()
    entities = async_add_entities.call_args.args[0]
    assert len(entities) == 1
    assert entities[0].unique_id == "test_device_id_climate"


async def test_set_temperature(
    entity: TornadoClimateEntity, mock_api: MagicMock
) -> None:
    """Test setting temperature."""
    await entity.async_set_temperature(**{ATTR_TEMPERATURE: 24.0})
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"temp": 240})


async def test_set_hvac_mode(entity: TornadoClimateEntity, mock_api: MagicMock) -> None:
    """Test setting HVAC mode."""
    await entity.async_set_hvac_mode(HVACMode.HEAT)
    mock_api.set_device_params.assert_called_once_with(
        MOCK_DEVICE, {"pwr": 1, "ac_mode": 1}
    )


async def test_turn_off(entity: TornadoClimateEntity, mock_api: MagicMock) -> None:
    """Test turning device off."""
    await entity.async_turn_off()
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"pwr": 0})


async def test_coordinator_update_error(
    hass: HomeAssistant, mock_api: MagicMock
) -> None:
    """Test coordinator update with error."""
    mock_api.get_devices.side_effect = Exception("API Error")
    coordinator = AuxCloudDataUpdateCoordinator(hass, mock_api)

    # Test that the coordinator's update method raises the exception
    with pytest.raises(Exception, match="API Error"):
        # ruff: noqa: SLF001
        await coordinator._async_update_data()


async def test_coordinator_retains_last_complete_params_on_partial_response(
    coordinator: AuxCloudDataUpdateCoordinator,
    entity: TornadoClimateEntity,
    mock_api: MagicMock,
) -> None:
    """Transient parameter failures retain the last valid climate state."""
    mock_api.get_devices.return_value = [
        {
            **MOCK_DEVICE,
            "params": None,
        }
    ]

    await coordinator.async_refresh()

    assert (
        coordinator.data[MOCK_DEVICE["endpointId"]]["params"] == MOCK_DEVICE["params"]
    )
    assert entity.available is True
    assert entity.current_temperature == CURRENT_TEMP


async def test_coordinator_merges_partial_params_with_last_complete_snapshot(
    coordinator: AuxCloudDataUpdateCoordinator,
    entity: TornadoClimateEntity,
    mock_api: MagicMock,
) -> None:
    """Partial parameter responses retain missing values from the last poll."""
    mock_api.get_devices.return_value = [
        {
            **MOCK_DEVICE,
            "params": {
                "pwr": 1,
                "ac_mode": 0,
                "temp": PARTIAL_TEMP_RAW,
            },
        }
    ]

    await coordinator.async_refresh()

    params = coordinator.data[MOCK_DEVICE["endpointId"]]["params"]
    assert params["temp"] == PARTIAL_TEMP_RAW
    assert params["envtemp"] == MOCK_DEVICE["params"]["envtemp"]
    assert entity.available is True
    assert entity.target_temperature == PARTIAL_TARGET_TEMP
    assert entity.current_temperature == CURRENT_TEMP


@pytest.fixture(autouse=True)
async def setup_comp(hass: HomeAssistant) -> None:
    """Set up things to be run when tests are started."""
    await hass.async_block_till_done()


@pytest.fixture(autouse=True)
async def cleanup_timers(hass: HomeAssistant) -> None:
    """Clean up timers after test."""
    yield
    import asyncio

    # Cancel all pending tasks
    current_task = asyncio.current_task()
    for task in asyncio.all_tasks():
        if task is not current_task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # Cancel all pending timers
    # ruff: noqa: SLF001
    for handle in hass.loop._scheduled:
        handle.cancel()

    # Allow the loop to process the cancellations
    await asyncio.sleep(0)


async def test_set_fan_mode(entity: TornadoClimateEntity, mock_api: MagicMock) -> None:
    """Test setting fan mode."""
    await entity.async_set_fan_mode("high")
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_mark": 3})


async def test_set_turbo_fan_mode(
    entity: TornadoClimateEntity,
    mock_api: MagicMock,
) -> None:
    """Test setting turbo fan mode."""
    await entity.async_set_fan_mode("turbo")
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_mark": 4})


async def test_set_silent_fan_mode(
    entity: TornadoClimateEntity,
    mock_api: MagicMock,
) -> None:
    """Test setting silent fan mode."""
    await entity.async_set_fan_mode("silent")
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_mark": 5})


async def test_set_swing_mode(
    entity: TornadoClimateEntity, mock_api: MagicMock
) -> None:
    """Test setting vertical and horizontal swing modes."""
    await entity.async_set_swing_mode(SWING_ON)
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_vdir": 1})

    mock_api.set_device_params.reset_mock()

    await entity.async_set_swing_horizontal_mode(SWING_ON)
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_hdir": 1})

    mock_api.set_device_params.reset_mock()

    await entity.async_set_swing_mode(SWING_OFF)
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_vdir": 0})

    mock_api.set_device_params.reset_mock()

    await entity.async_set_swing_horizontal_mode(SWING_OFF)
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"ac_hdir": 0})


async def test_turn_on(entity: TornadoClimateEntity, mock_api: MagicMock) -> None:
    """Test turning device on."""
    await entity.async_turn_on()
    mock_api.set_device_params.assert_called_once_with(MOCK_DEVICE, {"pwr": 1})


async def test_device_properties(entity: TornadoClimateEntity) -> None:
    """Test device properties."""
    assert entity.icon == "mdi:air-conditioner"
    assert entity.available is True
    assert entity.device_info == {
        "identifiers": {(DOMAIN, "test_device_id")},
        "name": "Tornado AC Test AC",
        "manufacturer": "Tornado",
        "model": "AUX Cloud",
    }


async def test_hvac_modes(entity: TornadoClimateEntity) -> None:
    """Test HVAC modes."""
    assert HVACMode.OFF in entity.hvac_modes
    assert HVACMode.COOL in entity.hvac_modes
    assert HVACMode.HEAT in entity.hvac_modes
    assert HVACMode.AUTO in entity.hvac_modes
    assert HVACMode.DRY in entity.hvac_modes
    assert HVACMode.FAN_ONLY in entity.hvac_modes


async def test_fan_modes(entity: TornadoClimateEntity) -> None:
    """Test fan modes."""
    assert "auto" in entity.fan_modes
    assert "low" in entity.fan_modes
    assert "medium" in entity.fan_modes
    assert "high" in entity.fan_modes
    assert "turbo" in entity.fan_modes
    assert "silent" in entity.fan_modes


async def test_temperature_limits(entity: TornadoClimateEntity) -> None:
    """Test temperature limits."""
    assert entity.min_temp == MIN_TEMP
    assert entity.max_temp == MAX_TEMP
    assert entity.temperature_unit == UnitOfTemperature.CELSIUS


async def test_coordinator_update_with_invalid_data(
    coordinator: AuxCloudDataUpdateCoordinator, entity: TornadoClimateEntity
) -> None:
    """Test coordinator update with invalid data."""
    previous_state = (
        entity.hvac_mode,
        entity.hvac_action,
        entity.fan_mode,
        entity.target_temperature,
        entity.current_temperature,
    )

    # Test with missing device
    coordinator.data = {}
    entity._handle_coordinator_update()
    assert entity.available is False
    assert (
        entity.hvac_mode,
        entity.hvac_action,
        entity.fan_mode,
        entity.target_temperature,
        entity.current_temperature,
    ) == previous_state

    # Test with invalid params
    coordinator.data = {MOCK_DEVICE["endpointId"]: {"params": {}}}
    entity._handle_coordinator_update()
    assert entity.available is False
    assert (
        entity.hvac_mode,
        entity.hvac_action,
        entity.fan_mode,
        entity.target_temperature,
        entity.current_temperature,
    ) == previous_state

    # A complete response restores state and availability.
    coordinator.data = {MOCK_DEVICE["endpointId"]: MOCK_DEVICE}
    entity._handle_coordinator_update()
    assert entity.available is True
    assert entity.hvac_mode == HVACMode.COOL
    assert entity.target_temperature == TARGET_TEMP
    assert entity.current_temperature == CURRENT_TEMP


@pytest.mark.parametrize("missing_field", ["pwr", "ac_mode", "temp", "envtemp"])
async def test_missing_required_field_keeps_previous_state(
    coordinator: AuxCloudDataUpdateCoordinator,
    entity: TornadoClimateEntity,
    missing_field: str,
) -> None:
    """Test that incomplete snapshots do not fabricate climate state."""
    previous_state = (
        entity.hvac_mode,
        entity.hvac_action,
        entity.fan_mode,
        entity.target_temperature,
        entity.current_temperature,
    )
    incomplete_params = MOCK_DEVICE["params"].copy()
    incomplete_params.pop(missing_field)
    coordinator.data = {
        MOCK_DEVICE["endpointId"]: {
            **MOCK_DEVICE,
            "params": incomplete_params,
        }
    }

    entity._handle_coordinator_update()

    assert entity.available is False
    assert (
        entity.hvac_mode,
        entity.hvac_action,
        entity.fan_mode,
        entity.target_temperature,
        entity.current_temperature,
    ) == previous_state


async def test_none_required_field_is_unavailable(
    coordinator: AuxCloudDataUpdateCoordinator, entity: TornadoClimateEntity
) -> None:
    """Test that a null required value is treated as incomplete."""
    params = MOCK_DEVICE["params"].copy()
    params["envtemp"] = None
    coordinator.data = {
        MOCK_DEVICE["endpointId"]: {
            **MOCK_DEVICE,
            "params": params,
        }
    }

    entity._handle_coordinator_update()

    assert entity.available is False
    assert entity.current_temperature == CURRENT_TEMP


async def test_non_dictionary_params_are_unavailable(
    coordinator: AuxCloudDataUpdateCoordinator, entity: TornadoClimateEntity
) -> None:
    """Test that a non-dictionary params response is rejected."""
    coordinator.data = {
        MOCK_DEVICE["endpointId"]: {
            **MOCK_DEVICE,
            "params": None,
        }
    }

    entity._handle_coordinator_update()

    assert entity.available is False
    assert entity.hvac_mode == HVACMode.COOL
    assert entity.target_temperature == TARGET_TEMP
    assert entity.current_temperature == CURRENT_TEMP


async def test_complete_off_snapshot_is_available(
    coordinator: AuxCloudDataUpdateCoordinator, entity: TornadoClimateEntity
) -> None:
    """Test that pwr=0 is accepted as a genuine complete off state."""
    coordinator.data = {
        MOCK_DEVICE["endpointId"]: {
            **MOCK_DEVICE,
            "params": {
                **MOCK_DEVICE["params"],
                "pwr": 0,
            },
        }
    }

    entity._handle_coordinator_update()

    assert entity.available is True
    assert entity.hvac_mode == HVACMode.OFF
    assert entity.hvac_action == HVACAction.OFF
    assert entity.target_temperature == TARGET_TEMP
    assert entity.current_temperature == CURRENT_TEMP


async def test_coordinator_failure_makes_entity_unavailable(
    coordinator: AuxCloudDataUpdateCoordinator, entity: TornadoClimateEntity
) -> None:
    """Test that coordinator/network failures override entity availability."""
    assert entity.available is True

    coordinator.last_update_success = False
    assert entity.available is False

    coordinator.last_update_success = True
    assert entity.available is True


async def test_set_invalid_temperature(
    entity: TornadoClimateEntity, mock_api: MagicMock
) -> None:
    """Test setting invalid temperature."""
    # Test with no temperature provided
    await entity.async_set_temperature()
    mock_api.set_device_params.assert_not_called()


async def test_api_error_handling(
    entity: TornadoClimateEntity, mock_api: MagicMock
) -> None:
    """Test API error handling."""
    # Simulate API error
    mock_api.set_device_params.side_effect = Exception("API Error")

    # Test temperature setting with error
    await entity.async_set_temperature(**{ATTR_TEMPERATURE: 24.0})
    mock_api.set_device_params.assert_called_once()

    # Test turn off with error
    mock_api.set_device_params.reset_mock()
    await entity.async_turn_off()
    mock_api.set_device_params.assert_called_once()


async def test_hvac_action_mapping(
    coordinator: AuxCloudDataUpdateCoordinator,
    entity: TornadoClimateEntity,
    mock_api: MagicMock,
) -> None:
    """Test HVAC action mapping for different modes."""

    async def mock_and_refresh(new_device_params: dict) -> None:
        """Update the mock device with new parameters and refresh coordinator."""
        # Update the MOCK_DEVICE with new parameters
        updated_device = {
            **MOCK_DEVICE,
            "params": {
                **MOCK_DEVICE["params"],
                **new_device_params,
            },
        }
        # Mock the API to return the updated device
        mock_api.get_devices.return_value = [updated_device]
        # Trigger a coordinator refresh which will fetch the updated data
        await coordinator.async_refresh()

    # Test cooling action (ac_mode:0 -> COOLING)
    await mock_and_refresh(
        {
            "pwr": 1,
            "ac_mode": 0,  # COOL mode (updated mapping)
            "temp": 250,  # 25.0°C target temperature
            "envtemp": 270,  # 27.0°C current temperature (needs cooling)
        }
    )
    assert entity.hvac_action == HVACAction.COOLING

    # Test heating action (ac_mode:1 -> HEATING)
    await mock_and_refresh(
        {
            "pwr": 1,
            "ac_mode": 1,  # HEAT mode
            "temp": 280,  # 28.0°C target temperature
            "envtemp": 260,  # 26.0°C current temperature (needs heating)
        }
    )
    assert entity.hvac_action == HVACAction.HEATING

    # Test drying action (ac_mode:2 -> DRYING)
    await mock_and_refresh(
        {
            "pwr": 1,
            "ac_mode": 2,  # DRY mode (updated mapping)
        }
    )
    assert entity.hvac_action == HVACAction.DRYING

    # Test fan action (ac_mode:3 -> FAN)
    await mock_and_refresh(
        {
            "pwr": 1,
            "ac_mode": 3,  # FAN_ONLY mode
        }
    )
    assert entity.hvac_action == HVACAction.FAN

    # Test auto action (ac_mode:4 -> AUTO/IDLE)
    await mock_and_refresh(
        {
            "pwr": 1,
            "ac_mode": 4,  # AUTO mode (updated mapping)
        }
    )
    assert entity.hvac_action == HVACAction.IDLE

    # Test off action (pwr:0 -> OFF)
    await mock_and_refresh(
        {
            "pwr": 0,
        }
    )
    assert entity.hvac_action == HVACAction.OFF
