cmake_minimum_required(VERSION 3.20)
project(RoboDojoHostPCService LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN")

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "This host build is for amd64")
endif()
if(NOT EXISTS "${XRBT_PC_SERVICE_SOURCE}/RoboticsServiceProcess/main.cpp")
  message(FATAL_ERROR "Set XRBT_PC_SERVICE_SOURCE to the current RoboticsService source directory")
endif()
find_package(Qt6 REQUIRED COMPONENTS Core Network Gui)
find_package(Protobuf REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(Threads REQUIRED)
set(RD "${XRBT_PC_SERVICE_SOURCE}")
set(GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GEN}")
set(PROTO "${RD}/PXREAService/linux_x86/PXREAService.proto")
add_custom_command(
  OUTPUT "${GEN}/PXREAService.pb.cc" "${GEN}/PXREAService.pb.h"
         "${GEN}/PXREAService.grpc.pb.cc" "${GEN}/PXREAService.grpc.pb.h"
  COMMAND protobuf::protoc -I "${RD}/PXREAService/linux_x86" -I "${Protobuf_INCLUDE_DIRS}"
          --cpp_out=${GEN} --grpc_out=${GEN}
          --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin> "${PROTO}"
  DEPENDS "${PROTO}" VERBATIM)
add_library(xrbt_proto STATIC "${GEN}/PXREAService.pb.cc" "${GEN}/PXREAService.grpc.pb.cc")
set_target_properties(xrbt_proto PROPERTIES AUTOMOC OFF)
target_include_directories(xrbt_proto PUBLIC "${GEN}")
target_link_libraries(xrbt_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)

file(GLOB COMMON "${RD}/CommonUtils/*.cpp" "${RD}/CommonUtils/*.h")
add_library(CommonUtils SHARED ${COMMON})
target_compile_definitions(CommonUtils PRIVATE COMMONUTILS_LIBRARY LINUX_x86 QT_MESSAGELOGCONTEXT)
target_include_directories(CommonUtils PUBLIC "${RD}/CommonUtils" "${RD}/DeviceConnectionManager")
target_link_libraries(CommonUtils PUBLIC Qt6::Core Qt6::Network Qt6::Gui)

file(GLOB_RECURSE DEVICE "${RD}/DeviceConnectionManager/*.cpp" "${RD}/DeviceConnectionManager/*.h")
add_library(DeviceConnectionManager SHARED ${DEVICE})
target_compile_definitions(DeviceConnectionManager PRIVATE DEVICECONNECTIONSDK_LIBRARY LINUX_x86)
target_include_directories(DeviceConnectionManager PUBLIC "${RD}/DeviceConnectionManager")
target_link_libraries(DeviceConnectionManager PUBLIC CommonUtils Qt6::Network)

file(GLOB_RECURSE BUSINESS "${RD}/Business/*.cpp" "${RD}/Business/*.h")
add_library(Business SHARED ${BUSINESS})
target_compile_definitions(Business PRIVATE BUSINESS_LIBRARY LINUX_x86 QT_MESSAGELOGCONTEXT)
target_include_directories(Business PUBLIC "${RD}/Business")
target_link_libraries(Business PUBLIC CommonUtils DeviceConnectionManager)

file(GLOB SERVER "${RD}/PXREAGRPCServer/*.cpp" "${RD}/PXREAGRPCServer/*.h")
add_library(PXREAGRPCServer SHARED ${SERVER})
target_compile_definitions(PXREAGRPCServer PRIVATE PXREASERVERSDK_LIBRARY LINUX_x86)
target_include_directories(PXREAGRPCServer PUBLIC "${RD}/PXREAGRPCServer")
target_link_libraries(PXREAGRPCServer PUBLIC Business xrbt_proto gRPC::grpc++_reflection Threads::Threads)

add_executable(RoboticsServiceProcess "${RD}/RoboticsServiceProcess/main.cpp"
               "${RD}/RoboticsServiceProcess/singleapplication.cpp"
               "${RD}/RoboticsServiceProcess/singleapplication.h")
target_compile_definitions(RoboticsServiceProcess PRIVATE LINUX_x86 APPVERSION=1.0.0.8 QT_NO_DEBUG)
target_link_libraries(RoboticsServiceProcess PRIVATE PXREAGRPCServer Business)
install(TARGETS RoboticsServiceProcess PXREAGRPCServer Business DeviceConnectionManager CommonUtils
        RUNTIME DESTINATION . LIBRARY DESTINATION .)
install(FILES "${RD}/Redistributable/linux/setting.ini" DESTINATION .)

add_executable(sdk_fixture "${CMAKE_CURRENT_SOURCE_DIR}/../tests/sdk_fixture.cpp")
set_target_properties(sdk_fixture PROPERTIES AUTOMOC OFF)
target_link_libraries(sdk_fixture PRIVATE xrbt_proto Threads::Threads)
