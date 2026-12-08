# VOLT's examples: each file is one program
file(GLOB _volt_examples CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
foreach(_volt_example IN LISTS _volt_examples)
  get_filename_component(_volt_name "${_volt_example}" NAME_WE)
  add_executable(volt_example_${_volt_name} "${_volt_example}")
  target_link_libraries(volt_example_${_volt_name} PRIVATE VOLT::volt)
endforeach()
