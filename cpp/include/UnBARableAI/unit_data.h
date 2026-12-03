/*!
 * \struct UnitData
 *
 * \copyright PHWT
 * \author Team UnBARableAI
 *
 * \brief Contains all relevant runtime information about a unit.
 *
 * This structure stores the current state of a game unit. it can be stored in the shared memory.
 * All units in the game have forms the observation.
 */
#pragma once

#include <cstdint>
#include <limits>

namespace UnBARableAINS {

namespace unit {

/**
 * \todo At this point, this could just as well be a class with methods like isDead.
 */
struct UnitData {
    bool operator==(const UnitData& other) const = default;

    uint32_t unit_id;
    uint32_t unit_def_id;
    // std::string unit_def_name;
    // std::string human_name;
    uint32_t team_id;
    uint32_t ally_team_id;
    float health;
    float max_health;
    float pos_x;
    float pos_y;
    float pos_z;
    float los_radius;
    float air_los_radius;
    bool is_dead;
    bool being_built;
    float build_progress;
    float capture_progress;
    float paralyze_damage;
    uint32_t command_target_unit_id{std::numeric_limits<uint32_t>::max()};
};

};  // namespace unit

};  // namespace UnBARableAINS
