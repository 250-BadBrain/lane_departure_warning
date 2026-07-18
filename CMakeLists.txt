cmake_minimum_required(VERSION 3.16)
project(lane_departure_warning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio video dnn)
find_package(Threads REQUIRED)

add_executable(lane_warning
    main.cpp
    LaneDetector.cpp
    VehicleDetector.cpp
)

target_include_directories(lane_warning PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(lane_warning PRIVATE ${OpenCV_LIBS} Threads::Threads)

if(MSVC)
    target_compile_options(lane_warning PRIVATE /W4 /permissive-)
else()
    target_compile_options(lane_warning PRIVATE -Wall -Wextra -Wpedantic)
endif()
