#pragma once

#include <cstdio>
#include <cstdlib>

// BIBBITY_CHECK(cond, msg): if cond is false, print where and why, then abort.
// On in every build (debug and release). Use it for programmer bugs at API boundaries:
// wrong shape, bad index, wrong rank. It runs once per call, not per element, so it's free.
//
// do { ... } while (0) makes the macro behave like one statement, so it's safe in an
// unbraced if/else.
#define BIBBITY_CHECK(cond, msg)                                                              \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #cond, \
                         msg);                                                                \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)
