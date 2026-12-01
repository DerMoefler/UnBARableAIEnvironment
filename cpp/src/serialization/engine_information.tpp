#ifndef ENGINE_INFORMATION_TPP_
#define ENGINE_INFORMATION_TPP_

#include <array>
#include <cstdint>
#include <type_traits>

#include "serialization/array.tpp"
#include "serialization/serialize_information.h"
#include "UnBARableAI/engine_information.hpp"
#include "UnBARableAI/engine_status.h"
#include "UnBARableAI/grpc_connection.hpp"

#include "serialization/engine_status.tpp"
#include "serialization/grpc_connection.tpp"

namespace UnBARableAINS::serialization {

template <>
struct SerializeInformation<EngineInformation> {
    using Type = EngineInformation;

    static constexpr bool c_serializable =
        Serializable<EngineStatus> && Serializable<GrpcConnection> &&
        Serializable<std::array<std::uint32_t, Type::c_max_unit_def_ids>> &&
        Serializable<std::uint32_t>;
    static constexpr bool c_inline = true;

    struct F_EngineStatus : detail::Field_t {
        using Type = EngineStatus;
    };

    struct F_GrpcConnection : detail::Field_t {
        using Type = GrpcConnection;
    };

    struct F_IsTruncated : detail::Field_t {
        using Type = bool;
    };

    struct F_UnitDefIds : detail::Field_t {
        using Type = std::array<std::uint32_t, EngineInformation::c_max_unit_def_ids>;
    };

    struct F_UnitDefIdCount : detail::Field_t {
        using Type = std::uint32_t;
    };

    using Fields = detail::Fields<F_EngineStatus, F_GrpcConnection, F_IsTruncated, F_UnitDefIds,
                                  F_UnitDefIdCount>;

    static constexpr EngineStatus get(std::type_identity<F_EngineStatus>,
                                      const Type& info) noexcept {
        return info.engineStatus;
    }

    static constexpr GrpcConnection get(std::type_identity<F_GrpcConnection>,
                                        const Type& info) noexcept {
        return info.grpcConnection;
    }

    static constexpr bool get(std::type_identity<F_IsTruncated>, const Type& info) noexcept {
        return info.isTruncated;
    }

    static constexpr const std::array<std::uint32_t, Type::c_max_unit_def_ids>& get(
        std::type_identity<F_UnitDefIds>, const Type& info) noexcept {
        return info.unitDefIds;
    }

    static constexpr std::uint32_t get(std::type_identity<F_UnitDefIdCount>,
                                       const Type& info) noexcept {
        return info.unitDefIdCount;
    }

    static constexpr Type constructFromFields(const EngineStatus status,
                                              const GrpcConnection connection,
                                              const bool isTruncated,
                                              const std::array<std::uint32_t,
                                                               Type::c_max_unit_def_ids> unitDefIds,
                                              const std::uint32_t unitDefIdCount) {
        return Type{.engineStatus = status,
                    .grpcConnection = connection,
                    .isTruncated = isTruncated,
                    .unitDefIds = unitDefIds,
                    .unitDefIdCount = unitDefIdCount};
    }
};

}  // namespace UnBARableAINS::serialization

#endif  // ENGINE_INFORMATION_TPP_
