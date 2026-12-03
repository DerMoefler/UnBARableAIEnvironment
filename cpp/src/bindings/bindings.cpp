#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <ranges>
#include <type_traits>

#include "../../include/UnBARableAI/action.h"
#include "../../include/UnBARableAI/engine_status.h"
#include "../../include/UnBARableAI/grpc_connection.hpp"
#include "../../include/UnBARableAI/unit_data.h"

#include "../../include/UnBARableAI/bar_shared_memory.h"

namespace py = pybind11;

using namespace UnBARableAINS;

using BarSharedMemory = memory::BarSharedMemory;

using Action = UnBARableAINS::Action;
using ActionId = UnBARableAINS::ActionId;
using EngineStatus = UnBARableAINS::EngineStatus;
using GrpcConnection = UnBARableAINS::GrpcConnection;
using UnitData = UnBARableAINS::unit::UnitData;

PYBIND11_MODULE(bar_ai, m) {
    m.doc() = "Python bindings for UnBARableAI";

    // -------------------------
    // ActionId
    // -------------------------

    py::enum_<ActionId>(m, "ActionId")
        .value("MoveRight", ActionId::MoveRight)
        .value("MoveLeft", ActionId::MoveLeft)
        .value("MoveUp", ActionId::MoveUp)
        .value("MoveDown", ActionId::MoveDown)
        .value("Attack", ActionId::Attack)
        .export_values();

    // -------------------------
    // EngineStatus
    // -------------------------

    py::enum_<EngineStatus>(m, "EngineStatus")
        .value("STARTING", EngineStatus::STARTING)
        .value("READY", EngineStatus::READY)
        .value("RUNNING", EngineStatus::RUNNING)
        .value("GAME_WON", EngineStatus::GAME_WON)
        .value("GAME_LOST", EngineStatus::GAME_LOST)
        .value("TRUNCATED", EngineStatus::TRUNCATED)
        .export_values();

    // -------------------------
    // EngineStatus
    // -------------------------

    py::class_<GrpcConnection>(m, "GrpcConnection")
        .def(py::init(
            [](const std::uint16_t port) -> GrpcConnection { return GrpcConnection{port}; }))
        .def_readwrite("port", &GrpcConnection::port);

    // -------------------------
    // UnitData
    // -------------------------

    py::class_<UnitData>(m, "UnitData")
        .def(py::init<>())
        .def(py::init<const UnitData&>(), py::arg("other"))

        .def_readwrite("unit_id", &UnitData::unit_id)
        .def_readwrite("unit_def_id", &UnitData::unit_def_id)

        .def_readwrite("team_id", &UnitData::team_id)
        .def_readwrite("ally_team_id", &UnitData::ally_team_id)

        .def_readwrite("health", &UnitData::health)
        .def_readwrite("max_health", &UnitData::max_health)

        .def_readwrite("pos_x", &UnitData::pos_x)
        .def_readwrite("pos_y", &UnitData::pos_y)
        .def_readwrite("pos_z", &UnitData::pos_z)

        .def_readwrite("los_radius", &UnitData::los_radius)
        .def_readwrite("air_los_radius", &UnitData::air_los_radius)

        .def_readwrite("is_dead", &UnitData::is_dead)
        .def_readwrite("being_built", &UnitData::being_built)

        .def_readwrite("build_progress", &UnitData::build_progress)
        .def_readwrite("capture_progress", &UnitData::capture_progress)
        .def_readwrite("paralyze_damage", &UnitData::paralyze_damage)
        .def_readwrite("command_target_unit_id", &UnitData::command_target_unit_id);

    // -------------------------
    // Action
    // -------------------------

    py::class_<Action>(m, "Action")
        .def(py::init<>())
        .def_readwrite("unit_id", &Action::unit_id)
        .def_readwrite("team_id", &Action::team_id)
        .def_readwrite("ally_team_id", &Action::ally_team_id)
        .def_readwrite("action_id", &Action::action_id)
        .def_readwrite("target_unit_id", &Action::target_unit_id);

    // -------------------------
    // SharedMemory
    // -------------------------

    py::class_<BarSharedMemory>(m, "SharedMemory")
        .def_static("create", &BarSharedMemory::create, py::arg("name"), py::arg("status"),
                    py::arg("connection"), py::arg("initial_num_ally_units"),
                    py::arg("initial_num_enemy_units"))
        .def_static("open", &BarSharedMemory::open, py::arg("name"))
        .def_static("remove", &BarSharedMemory::remove, py::arg("name"))
        .def("get_name", &BarSharedMemory::getName)
        .def("clear_units_and_actions", &BarSharedMemory::clearUnitsAndActions)
        .def("get_unit_data_ids",
             [](const BarSharedMemory& shm) -> std::vector<BarSharedMemory::SerializableId> {
                 return shm.getIdsForType(std::type_identity<BarSharedMemory::UnitDataOpt>{});
             })
        .def("get_action_ids",
             [](const BarSharedMemory& shm) -> std::vector<BarSharedMemory::SerializableId> {
                 return shm.getIdsForType(std::type_identity<BarSharedMemory::ActionOpt>{});
             })
        .def("update_unit_data", &BarSharedMemory::updateUnitData, py::arg("unit_serializable_id"),
             py::arg("unit_data"))
        .def("update_action", &BarSharedMemory::updateAction, py::arg("action_serializable_id"),
             py::arg("action"))
        .def("get_engine_status", &BarSharedMemory::getEngineStatus)
        .def("get_unit_def_ids", &BarSharedMemory::getUnitDefIds)
        .def("read_all_units",
             [](const BarSharedMemory& shm) -> std::vector<UnitData> {
                 auto unitOpts = shm.readAll<BarSharedMemory::UnitDataOpt>();

                 std::vector<UnitData> result;
                 result.reserve(unitOpts.size());

                 for (auto& unit :
                      unitOpts | std::views::filter([](const auto& u) { return u.has_value(); })) {
                     result.push_back(std::move(*unit));
                 }

                 return result;
             })
        .def("get_own_team_id", &BarSharedMemory::getOwnTeamId);
    //
    //        .def("write_engine_status", &BarSharedMemory::writeEngineStatus,
    //        py::arg("status"))
    //
    //
    //        .def("read_all_engine_statuses",
    //             [](BarSharedMemory& sharedMemory) { return
    //             sharedMemory.readAll<EngineStatus>();
    //             })
    //

    ;
}
