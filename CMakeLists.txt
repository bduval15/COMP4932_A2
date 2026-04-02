cmake_minimum_required(VERSION 3.20)
project(COMP4932_A2)

set(CMAKE_CXX_STANDARD 20)

set(OpenCV_DIR "C:/opencv/build/x64/vc16/lib")

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(COMP4932_A2 main.cpp)
target_link_libraries(COMP4932_A2 ${OpenCV_LIBS})