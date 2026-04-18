cmake_minimum_required(VERSION 3.16)
project(yolo_shm)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Find Python and Pybind11
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

# Use PkgConfig for ZMQ since No ZMQ Config file found
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED libzmq)

fins_add_node(${PROJECT_NAME} nodes.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ZMQ_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE 
    ${OpenCV_LIBS}
    ${ZMQ_LIBRARIES}
    Python3::Python
    pybind11::module
    rt
)