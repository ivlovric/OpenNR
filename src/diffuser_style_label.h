// [stylelabel 2026-12-27] Baseline style helpers for the Diffuser style dropdown.
// Primary baseline file is styles/game_faithful.kstyle, with backward-compatible fallback to styles/default.kstyle.
// Both are always displayed as "Game faithful" (never "default").
#pragma once
#include <string>

inline bool IsBaselineStyleName(const std::string& internalName) {
    return internalName == "game_faithful" || internalName == "default";
}

inline std::string DiffuserStyleDisplayLabel(const std::string& internalName) {
    return IsBaselineStyleName(internalName) ? std::string("Game faithful") : internalName;
}
