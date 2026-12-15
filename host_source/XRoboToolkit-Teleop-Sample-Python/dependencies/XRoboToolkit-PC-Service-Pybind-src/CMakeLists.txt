cmake_minimum_required(VERSION 3.14)

project(XRoboToolkitSDKPython LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

cmake_host_system_information(RESULT ISA_NAME QUERY OS_PLATFORM)
message(STATUS "OS_PLATFORM (ISA_NAME): ${ISA_NAME}")

include(GNUInstallDirs)
find_package(pybind11 REQUIRED)

if(DEFINED ENV{XRBT_SDK_ROOT} AND NOT "$ENV{XRBT_SDK_ROOT}" STREQUAL "")
  set(XRBT_SDK_ROOT "$ENV{XRBT_SDK_ROOT}")
else()
  set(XRBT_SDK_ROOT "/opt/apps/roboticsservice/SDK")
endif()

set(_include_candidates
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/include/${ISA_NAME}"
  "${XRBT_SDK_ROOT}/include"
)
find_path(XRBT_SDK_INCLUDE_DIR PXREARobotSDK.h HINTS ${_include_candidates})
if(NOT XRBT_SDK_INCLUDE_DIR)
  message(FATAL_ERROR "Unable to find PXREARobotSDK.h. Set XRBT_SDK_ROOT or provide repo-local include files.")
endif()

if(ISA_NAME STREQUAL "aarch64")
  set(_library_candidates
    "${PROJECT_SOURCE_DIR}/lib/aarch64"
    "${XRBT_SDK_ROOT}/arm64"
  )
else()
  set(_library_candidates
    "${PROJECT_SOURCE_DIR}/lib"
    "${XRBT_SDK_ROOT}"
  )
endif()

if(NOT XRBT_SDK_LIBRARY)
  find_library(XRBT_SDK_LIBRARY PXREARobotSDK HINTS ${_library_candidates})
endif()
if(NOT XRBT_SDK_LIBRARY)
  message(FATAL_ERROR "Unable to find libPXREARobotSDK.so. Set XRBT_SDK_ROOT or provide repo-local libraries.")
endif()

pybind11_add_module(_native MODULE bindings/py_bindings.cpp)
target_include_directories(_native PRIVATE ${XRBT_SDK_INCLUDE_DIR})
target_link_libraries(_native PRIVATE pybind11::module ${XRBT_SDK_LIBRARY})
set_target_properties(_native PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)

install(TARGETS _native
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

include(CTest)
if(BUILD_TESTING)
  add_executable(controller_snapshot_test tests/controller_snapshot_test.cpp)
  target_include_directories(controller_snapshot_test PRIVATE bindings)
  add_test(NAME controller_snapshot_parser COMMAND controller_snapshot_test)
endif()
