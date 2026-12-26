cmake_minimum_required(VERSION 3.18)
project(timing_rst LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(OpenMP REQUIRED)
# Use the same pybind11 headers as the active PyTorch installation.
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "from pathlib import Path; import torch; print(Path(torch.__file__).parent / 'include')"
  OUTPUT_VARIABLE torch_include OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT EXISTS "${torch_include}/pybind11/numpy.h")
  message(FATAL_ERROR "Install PyTorch in the selected Python environment first")
endif()

set(modules routing_core policy enhance)
foreach(name IN LISTS modules)
  Python3_add_library(${name} MODULE WITH_SOABI large/native/${name}.cpp)
  target_include_directories(${name} PRIVATE "${torch_include}")
  target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
  target_compile_features(${name} PRIVATE cxx_std_17)
  set_target_properties(${name} PROPERTIES CXX_VISIBILITY_PRESET hidden
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/large/native")
endforeach()
add_custom_target(basement DEPENDS policy routing_core)
