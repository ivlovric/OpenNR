// [v1-names 2026-12-27] Clean user-facing v1 display names for OpenNR models.
// Display only: internal model stems (g_netNames / INI NetName) are unchanged for config compatibility.
#pragma once
#include <cctype>
#include <string>
#include "legacy_model_names.h"

inline std::string ModelDisplayName(const std::string& rawNet) {
    std::string base = rawNet;
    bool isLocal = false;
    const std::string kLocal = " [local]";
    if (base.size() >= kLocal.size() && base.compare(base.size() - kLocal.size(), kLocal.size(), kLocal) == 0) {
        base.erase(base.size() - kLocal.size());
        isLocal = true;
    }

    auto toLower = [](const std::string& s) {
        std::string r = s;
        for (char& ch : r) ch = (char)std::tolower((unsigned char)ch);
        return r;
    };
    const std::string lo = toLower(base);

    std::string out;
    if ((OpenNRLegacyEnhancerPrefix(lo) && OpenNRLegacyEnhancerRgb(lo)) || lo.find("enhancer_v1") != std::string::npos) {
        out = "OpenNR Enhancer v1";
    } else if (lo.find("kpcn") != std::string::npos) {
        out = "OpenNR Denoiser";
    } else if (lo.find("diffuser") != std::string::npos) {
        // Parse optional depth (<D>d<S>s -> <D>D+<S>S) and width (w<W>) tokens from stem
        std::string depthTok, widthTok;
        size_t i = 0;
        while (i < lo.size()) {
            size_t j = lo.find('_', i);
            std::string tok = (j == std::string::npos) ? lo.substr(i) : lo.substr(i, j - i);
            // Check <digits>d<digits>s
            if (depthTok.empty() && tok.size() >= 4 && tok.back() == 's') {
                size_t dpos = tok.find('d');
                if (dpos != std::string::npos && dpos > 0 && dpos + 1 < tok.size() - 1) {
                    bool ok = true;
                    for (size_t k = 0; k < dpos; k++) if (!std::isdigit((unsigned char)tok[k])) ok = false;
                    for (size_t k = dpos + 1; k < tok.size() - 1; k++) if (!std::isdigit((unsigned char)tok[k])) ok = false;
                    if (ok) depthTok = tok.substr(0, dpos) + "D+" + tok.substr(dpos + 1, tok.size() - dpos - 2) + "S";
                }
            }
            // Check w<digits>
            if (widthTok.empty() && tok.size() >= 2 && tok[0] == 'w') {
                bool ok = true;
                for (size_t k = 1; k < tok.size(); k++) if (!std::isdigit((unsigned char)tok[k])) ok = false;
                if (ok) widthTok = tok;
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
        if (!depthTok.empty() && (lo.find("_taef2skip") != std::string::npos || lo.find("_taef2") != std::string::npos)) {
            // Focal attention is the attention used by these packages, not a separate menu variant.
            out = "OpenNR Diffuser (" + depthTok + " Fast" + ") v1";
        }
        else if (!depthTok.empty() && !widthTok.empty())
            out = "OpenNR Diffuser (" + depthTok + " " + widthTok + ") v1";
        else if (!depthTok.empty())
            out = "OpenNR Diffuser (" + depthTok + ") v1";
        else
            out = "OpenNR Diffuser v1";
    } else {
        out = base;
    }

    if (isLocal) out += kLocal;
    return out;
}
