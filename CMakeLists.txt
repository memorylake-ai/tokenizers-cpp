cmake_minimum_required(VERSION 3.19...3.30)
project(tokenizers_cpp VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

set(TOKENIZERS_CPP_MSVC_RUNTIME_LIBRARY "" CACHE STRING "MSVC runtime library setting (One of MT or MD)")

# update to contain more rust flags
set(TOKENIZERS_CPP_RUST_FLAGS "")
set(TOKENIZERS_CPP_CARGO_TARGET "")

if(TOOLCHAIN_DIR AND NOT TOOLCHAIN_DIR MATCHES "/$")
  set(TOOLCHAIN_DIR "${TOOLCHAIN_DIR}/")
endif()

if(MSVC)
  if(TOKENIZERS_CPP_MSVC_RUNTIME_LIBRARY STREQUAL "MT")
    list(APPEND TOKENIZERS_CPP_RUST_FLAGS -Ctarget-feature=+crt-static)
  elseif(TOKENIZERS_CPP_MSVC_RUNTIME_LIBRARY STREQUAL "MD")
    list(APPEND TOKENIZERS_CPP_RUST_FLAGS -Ctarget-feature=-crt-static)
  elseif(TOKENIZERS_CPP_MSVC_RUNTIME_LIBRARY)
    message(WARNING "Invalid value for TOKENIZERS_CPP_MSVC_RUNTIME_LIBRARY. Ignoring.")
  endif()
endif()

# extra link libraries
set(TOKENIZERS_CPP_LINK_LIBS "")
set(TOKENIZERS_C_LINK_LIBS "")
set(CARGO_EXTRA_ENVS "")
message(STATUS "system-name" ${CMAKE_SYSTEM_NAME})

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND TOKENIZERS_C_LINK_LIBS ${CMAKE_DL_LIBS})
  if (CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(TOKENIZERS_CPP_CARGO_TARGET aarch64-unknown-linux-gnu)
    set(CARGO_EXTRA_ENVS
      AR_${TOKENIZERS_CPP_CARGO_TARGET}=${TOOLCHAIN_DIR}${TOKENIZERS_CPP_CARGO_TARGET}-ar
      CC_${TOKENIZERS_CPP_CARGO_TARGET}=${TOOLCHAIN_DIR}${TOKENIZERS_CPP_CARGO_TARGET}-gcc
      CXX_${TOKENIZERS_CPP_CARGO_TARGET}=${TOOLCHAIN_DIR}${TOKENIZERS_CPP_CARGO_TARGET}-g++
    )
  endif()
elseif (CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  set(TOKENIZERS_CPP_CARGO_TARGET wasm32-unknown-emscripten)
elseif (CMAKE_SYSTEM_NAME STREQUAL "iOS")
  if (CMAKE_OSX_SYSROOT MATCHES ".*iPhoneSimulator\\.platform.*")
    if(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
      set(TOKENIZERS_CPP_CARGO_TARGET x86_64-apple-ios)
    else ()
      set(TOKENIZERS_CPP_CARGO_TARGET aarch64-apple-ios-sim)
    endif ()
  else ()
    set(TOKENIZERS_CPP_CARGO_TARGET aarch64-apple-ios)
  endif ()
  # add extra dependency needed for rust tokenizer in iOS
  find_library(FOUNDATION_LIB Foundation)
  find_library(SECURITY_LIB Security)
  list(APPEND TOKENIZERS_C_LINK_LIBS ${FOUNDATION_LIB} ${SECURITY_LIB})
elseif (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  if (CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    set(TOKENIZERS_CPP_CARGO_TARGET aarch64-apple-darwin)
  endif()
  if (CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CARGO_EXTRA_ENVS
      MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
    )
  endif()
elseif (CMAKE_SYSTEM_NAME STREQUAL "Android")
  if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(TOKENIZERS_CPP_CARGO_TARGET aarch64-linux-android)
  elseif (ANDROID_ABI STREQUAL "armeabi-v7a")
    set(TOKENIZERS_CPP_CARGO_TARGET armv7-linux-androideabi)
  elseif (ANDROID_ABI STREQUAL "x86_64")
    set(TOKENIZERS_CPP_CARGO_TARGET x86_64-linux-android)
  elseif (ANDROID_ABI STREQUAL "x86")
    set(TOKENIZERS_CPP_CARGO_TARGET i686-linux-android)
  endif()
  set(CARGO_EXTRA_ENVS
    AR_${TOKENIZERS_CPP_CARGO_TARGET}=${ANDROID_TOOLCHAIN_ROOT}/bin/llvm-ar
    CC_${TOKENIZERS_CPP_CARGO_TARGET}=${ANDROID_TOOLCHAIN_ROOT}/bin/${TOKENIZERS_CPP_CARGO_TARGET}${ANDROID_NATIVE_API_LEVEL}-clang
    CXX_${TOKENIZERS_CPP_CARGO_TARGET}=${ANDROID_TOOLCHAIN_ROOT}/bin/${TOKENIZERS_CPP_CARGO_TARGET}${ANDROID_NATIVE_API_LEVEL}-clang++
  )
elseif (CMAKE_SYSTEM_NAME STREQUAL "Windows")
  string(TOUPPER "${CMAKE_SYSTEM_PROCESSOR}" _proc_upper)
  if(_proc_upper STREQUAL "ARM64" OR _proc_upper STREQUAL "AARCH64")
    set(TOKENIZERS_CPP_CARGO_TARGET aarch64-pc-windows-msvc)
  else()
    set(TOKENIZERS_CPP_CARGO_TARGET x86_64-pc-windows-msvc)
  endif()
  unset(_proc_upper)
endif()

if(WIN32)
  list(APPEND TOKENIZERS_C_LINK_LIBS
    ntdll wsock32 ws2_32 Bcrypt
    iphlpapi userenv psapi
  )
endif()

set(TOKENIZERS_CPP_CARGO_FLAGS "")
set(TOKENIZERS_CPP_CARGO_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(TOKENIZERS_CPP_CARGO_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})

if (NOT TOKENIZERS_CPP_CARGO_TARGET STREQUAL "")
    list(APPEND TOKENIZERS_CPP_CARGO_FLAGS --target ${TOKENIZERS_CPP_CARGO_TARGET})
    set(TOKENIZERS_CPP_CARGO_BINARY_DIR
        "${TOKENIZERS_CPP_CARGO_BINARY_DIR}/${TOKENIZERS_CPP_CARGO_TARGET}")
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(TOKENIZERS_CPP_CARGO_BINARY_DIR "${TOKENIZERS_CPP_CARGO_BINARY_DIR}/debug")
else ()
    list(APPEND TOKENIZERS_CPP_CARGO_FLAGS --release)
    set(TOKENIZERS_CPP_CARGO_BINARY_DIR "${TOKENIZERS_CPP_CARGO_BINARY_DIR}/release")
endif ()

get_filename_component(TOKENIZERS_CPP_ROOT ${CMAKE_CURRENT_LIST_FILE} DIRECTORY)
set(TOKENIZERS_CPP_CARGO_SOURCE_PATH ${TOKENIZERS_CPP_ROOT}/rust)

option(MSGPACK_USE_BOOST "Use Boost libraried" OFF)
add_subdirectory(msgpack)

option(MLC_ENABLE_SENTENCEPIECE_TOKENIZER "Enable SentencePiece tokenizer" ON)

if(WIN32)
  set(TOKENIZERS_RUST_CARGO_LIB "${TOKENIZERS_CPP_CARGO_BINARY_DIR}/tokenizers_c.lib")
  set(TOKENIZERS_RUST_LIB "${CMAKE_CURRENT_BINARY_DIR}/tokenizers_c.lib")
else()
  set(TOKENIZERS_RUST_CARGO_LIB "${TOKENIZERS_CPP_CARGO_BINARY_DIR}/libtokenizers_c.a")
  set(TOKENIZERS_RUST_LIB "${CMAKE_CURRENT_BINARY_DIR}/libtokenizers_c.a")
endif()
get_filename_component(TOKENIZERS_RUST_LIB_NAME "${TOKENIZERS_RUST_LIB}" NAME)
set(TOKENIZERS_CPP_INCLUDE ${TOKENIZERS_CPP_ROOT}/include)

# Find cargo executable
if(CMAKE_HOST_WIN32)
    set(USER_HOME "$ENV{USERPROFILE}")
else()
    set(USER_HOME "$ENV{HOME}")
endif()
if(NOT DEFINED CARGO_HOME)
    if("$ENV{CARGO_HOME}" STREQUAL "")
        set(CARGO_HOME "${USER_HOME}/.cargo")
    else()
        set(CARGO_HOME "$ENV{CARGO_HOME}")
    endif()
endif()

find_program(CARGO_EXECUTABLE cargo
 HINTS "${CARGO_HOME}"
 PATH_SUFFIXES "bin")
mark_as_advanced(CARGO_EXECUTABLE)

if(NOT CARGO_EXECUTABLE)
  message(FATAL_ERROR "tokenizers-cpp requires Cargo; install a Rust toolchain or set CARGO_HOME")
endif()

list(JOIN TOKENIZERS_CPP_RUST_FLAGS " " TOKENIZERS_CPP_RUST_FLAGS_STRING)

# NOTE: need to use cmake -E env to be portable in win
add_custom_command(
  OUTPUT ${TOKENIZERS_RUST_LIB}
  DEPENDS
  ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/Cargo.toml
  ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/Cargo.lock
  ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/src/lib.rs
  ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}/src/decode_stream.rs
  COMMAND
  ${CMAKE_COMMAND} -E env
  CARGO_TARGET_DIR=${TOKENIZERS_CPP_CARGO_TARGET_DIR}
  ${CARGO_EXTRA_ENVS}
  MAKEFLAGS=
  RUSTFLAGS=${TOKENIZERS_CPP_RUST_FLAGS_STRING}
  ${CARGO_EXECUTABLE} build --locked ${TOKENIZERS_CPP_CARGO_FLAGS}
  WORKING_DIRECTORY ${TOKENIZERS_CPP_CARGO_SOURCE_PATH}
  COMMAND
  ${CMAKE_COMMAND} -E copy_if_different
  ${TOKENIZERS_RUST_CARGO_LIB} ${TOKENIZERS_RUST_LIB}
  VERBATIM
)
add_custom_target(tokenizers_c_build DEPENDS ${TOKENIZERS_RUST_LIB})

# Model the Rust static library as a target so downstream users receive its
# complete platform link interface rather than having to assemble archives.
add_library(tokenizers_cpp::tokenizers_c STATIC IMPORTED GLOBAL)
add_library(tokenizers_c ALIAS tokenizers_cpp::tokenizers_c)
set_target_properties(
  tokenizers_cpp::tokenizers_c
  PROPERTIES
    IMPORTED_LOCATION "${TOKENIZERS_RUST_LIB}"
    INTERFACE_LINK_LIBRARIES "${TOKENIZERS_C_LINK_LIBS}"
)

set(
  TOKENIZER_CPP_SRCS
  src/tokenizer.cc
  src/huggingface_tokenizer.cc
  src/rwkv_world_tokenizer.cc
)
if(MLC_ENABLE_SENTENCEPIECE_TOKENIZER)
  list(APPEND TOKENIZER_CPP_SRCS src/sentencepiece_tokenizer.cc)
else()
  list(APPEND TOKENIZER_CPP_SRCS src/sentencepiece_tokenizer_disabled.cc)
endif()
add_library(tokenizers_cpp STATIC ${TOKENIZER_CPP_SRCS})
add_library(tokenizers_cpp::tokenizers_cpp ALIAS tokenizers_cpp)
add_dependencies(tokenizers_cpp tokenizers_c_build)
# The installed static archive is consumed by shared libraries such as yallm,
# so it must not depend on a parent project enabling PIC globally.
set_target_properties(tokenizers_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tokenizers_cpp PRIVATE msgpack/include)
target_include_directories(
  tokenizers_cpp
  PUBLIC
    $<BUILD_INTERFACE:${TOKENIZERS_CPP_INCLUDE}>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(tokenizers_cpp PRIVATE msgpack-cxx)

if(MLC_ENABLE_SENTENCEPIECE_TOKENIZER)
  target_compile_definitions(tokenizers_cpp PRIVATE MLC_ENABLE_SENTENCEPIECE_TOKENIZER)
  target_include_directories(tokenizers_cpp PRIVATE sentencepiece/src)

  # sentencepiece config
  option(SPM_ENABLE_SHARED "override sentence piece config" OFF)
  option(SPM_ENABLE_TCMALLOC "" OFF)
  # provide macro if it does not exist in cmake system
  # it is OK to skip those since we do not provide these apps in the ios
  # instead just link to the sentencepiece directly
  if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    macro(set_xcode_property TARGET XCODE_PROPERTY XCODE_VALUE)
      set_property(TARGET ${TARGET} PROPERTY XCODE_ATTRIBUTE_${XCODE_PROPERTY} ${XCODE_VALUE})
    endmacro()
  endif()
  add_subdirectory(sentencepiece sentencepiece EXCLUDE_FROM_ALL)
  target_link_libraries(tokenizers_cpp PRIVATE sentencepiece-static)
endif()

target_link_libraries(
  tokenizers_cpp
  PRIVATE
    tokenizers_cpp::tokenizers_c
    ${TOKENIZERS_CPP_LINK_LIBS}
)

option(TOKENIZERS_CPP_BUILD_TESTS "Build tokenizers-cpp self-contained tests" OFF)
if(TOKENIZERS_CPP_BUILD_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)
  add_executable(tokenizers_cpp_tests tests/tokenizers_cpp_test.cc)
  target_link_libraries(tokenizers_cpp_tests PRIVATE tokenizers_cpp Threads::Threads)
  add_test(NAME tokenizers_cpp_tests COMMAND tokenizers_cpp_tests)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(TOKENIZERS_CPP_INSTALL_CMAKEDIR
    "${CMAKE_INSTALL_LIBDIR}/cmake/tokenizers_cpp"
    CACHE STRING
    "Directory for the tokenizers-cpp CMake package")

install(
  TARGETS tokenizers_cpp
  EXPORT tokenizers_cpp-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
  FILES
    "${TOKENIZERS_CPP_INCLUDE}/tokenizers_c.h"
    "${TOKENIZERS_CPP_INCLUDE}/tokenizers_cpp.h"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
  FILES "${TOKENIZERS_RUST_LIB}"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(
  EXPORT tokenizers_cpp-targets
  FILE tokenizers_cpp-targets.cmake
  NAMESPACE tokenizers_cpp::
  DESTINATION "${TOKENIZERS_CPP_INSTALL_CMAKEDIR}"
)

configure_package_config_file(
  cmake/tokenizers_cpp-config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/tokenizers_cpp-config.cmake"
  INSTALL_DESTINATION "${TOKENIZERS_CPP_INSTALL_CMAKEDIR}"
  PATH_VARS
    CMAKE_INSTALL_INCLUDEDIR
    CMAKE_INSTALL_LIBDIR
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/tokenizers_cpp-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMinorVersion
)
install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/tokenizers_cpp-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/tokenizers_cpp-config-version.cmake"
  DESTINATION "${TOKENIZERS_CPP_INSTALL_CMAKEDIR}"
)
