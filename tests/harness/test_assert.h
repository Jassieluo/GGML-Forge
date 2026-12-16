#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace testing {

inline int& failure_counter() noexcept {
    static int count = 0;
    return count;
}

inline int failure_count() noexcept {
    return failure_counter();
}

inline void reset_failures() noexcept {
    failure_counter() = 0;
}

inline bool check(
    bool cond, const std::string& msg, const char* file = nullptr, int line = 0
) {
    if (cond) return true;
    std::cerr << "FAIL";
    if (file) {
        std::cerr << " (" << file << ":" << line << ")";
    }
    std::cerr << ": " << msg << '\n';
    ++failure_counter();
    return false;
}

inline bool check_near(
    float actual, float expected, float tol, const std::string& label,
    const char* file = nullptr, int line = 0
) {
    const float diff = std::fabs(actual - expected);
    if (std::isfinite(actual) && diff <= tol) return true;
    std::ostringstream oss;
    oss << label << " expected=" << expected << " actual=" << actual
        << " diff=" << diff << " tol=" << tol;
    return check(false, oss.str(), file, line);
}

inline float max_abs_diff(
    const std::vector<float>& actual, const std::vector<float>& expected
) {
    const size_t n = std::min(actual.size(), expected.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, std::fabs(actual[i] - expected[i]));
    }
    if (actual.size() != expected.size()) {
        return std::numeric_limits<float>::infinity();
    }
    return max_err;
}

inline int exit_code_from_failures() noexcept {
    return failure_counter() == 0 ? 0 : 1;
}

} // namespace testing

#define TEST_CHECK(cond)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__   \
                      << ": " #cond << std::endl;                            \
            return false;                                                    \
        }                                                                    \
    } while (false)

#define TEST_CHECK_MSG(cond, msg)                                            \
    ::testing::check((cond), (msg), __FILE__, __LINE__)

#define TEST_CHECK_NEAR(actual, expected, tol)                               \
    ::testing::check_near(                                                   \
        (actual), (expected), (tol), #actual " vs " #expected, __FILE__, __LINE__)
