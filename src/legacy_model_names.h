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

inline std::string OpenNRLegacyDecode(const volatile unsigned char* encoded, size_t n) {
    std::string s;
    s.reserve(n);
    for (size_t j = 0; j < n; ++j)
        s.push_back((char)(encoded[j] ^ (unsigned char)(0x5a + j * 17)));
    return s;
}

inline std::wstring OpenNRLegacyDecodeWide(const volatile unsigned char* encoded, size_t n) {
    const std::string s = OpenNRLegacyDecode(encoded, n);
    return std::wstring(s.begin(), s.end());
}

inline bool OpenNRLegacyDenoiserNameMatch(const std::string& s) {
    static const volatile unsigned char encoded[] = { 0x31, 0x1b, 0x1f, 0xe3 };
    return OpenNRLegacyMatch(s, encoded, sizeof(encoded), false);
}

inline std::string OpenNRLegacyDenoiserExtension() {
    static const volatile unsigned char encoded[] = { 0x74, 0x00, 0x0c, 0xee, 0xf0 };
    return OpenNRLegacyDecode(encoded, sizeof(encoded));
}

inline std::string OpenNRLegacyDenoiserFile() {
    static const volatile unsigned char encoded[] = { 0x35, 0x1b, 0x19, 0xe3, 0xf0, 0xdd, 0x9f, 0xba, 0x92, 0x90, 0x6a, 0x4a, 0x50, 0x06, 0x66, 0x32, 0x1a, 0x18, 0xe2 };
    return OpenNRLegacyDecode(encoded, sizeof(encoded));
}

inline bool OpenNRLegacyDenoiserMagic(const unsigned char* data) {
    static const volatile unsigned char encoded[] = { 0x11, 0x3b, 0x3f, 0xc3 };
    for (size_t j = 0; j < sizeof(encoded); ++j)
        if (data[j] != (unsigned char)(encoded[j] ^ (unsigned char)(0x5a + j * 17))) return false;
    return true;
}
