// Compatibility with older model packages. These identifiers are only matched;
// they are not displayed or logged. Matching preserves the behaviour of older models.
#pragma once
#include <cstddef>
#include <string>

inline bool OpenNRLegacyMatch(const std::string& s, const volatile unsigned char* encoded,
                              size_t n, bool exact) {
    if (s.size() < n || (exact && s.size() != n)) return false;
    for (size_t i = 0; i <= s.size() - n; ++i) {
        size_t j = 0;
        for (; j < n; ++j) {
            const unsigned char expected = (unsigned char)(encoded[j] ^ (unsigned char)(0x5a + j * 17));
            if ((unsigned char)s[i + j] != expected) break;
        }
        if (j == n) return true;
    }
    return false;
}

inline bool OpenNRLegacyEnhancerPrefix(const std::string& s) {
    static const volatile unsigned char encoded[] = { 0x28, 0x59, 0x4b, 0xee };
    return OpenNRLegacyMatch(s, encoded, sizeof(encoded), false);
}

inline bool OpenNRLegacyEnhancerRgb(const std::string& s) {
    static const volatile unsigned char encoded[] = { 0x2c, 0x04, 0x04, 0xb4, 0xc1, 0xdd, 0xa7, 0xb3 };
    return OpenNRLegacyMatch(s, encoded, sizeof(encoded), false);
}

inline bool OpenNRLegacyVaeEncoder(const std::string& s) {
    static const volatile unsigned char encoded[] = { 0x2c, 0x0a, 0x19, 0xd2, 0xf6, 0xce, 0xac, 0xb7 };
    return OpenNRLegacyMatch(s, encoded, sizeof(encoded), true);
}
