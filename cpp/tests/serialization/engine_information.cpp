#include "UnBARableAI/engine_information.hpp"
#include "serialization/engine_information.tpp"
#include "serialization/trivial_serializable.hpp"

namespace {

using namespace UnBARableAINS;
using namespace serialization;

static_assert(Serializable<EngineInformation>, "EngineInformation cannot be properly serialized");
static_assert(TrivialSerializable<EngineInformation>,
              "EngineInformation must support in-place shared-memory updates");
constexpr EngineInformation engineInformation{
    .engineStatus = EngineStatus::RUNNING,
    .grpcConnection = GrpcConnection{12345},
    .isTruncated = true,
    .unitDefIds = {120, 173, 384},
    .unitDefIdCount = 3};
constexpr auto serializedEngineInformation = serialize<EngineInformation>(engineInformation);
constexpr auto deserializedEngineInformation =
    deserialize<EngineInformation>(serializedEngineInformation);
static_assert(engineInformation == deserializedEngineInformation,
              "(De-)Serialization of EngineInformation not working");

}  // namespace
