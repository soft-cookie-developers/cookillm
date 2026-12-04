add_executable(cookillm-inspect inspect/main.cpp inspect/report.cpp)
target_link_libraries(cookillm-inspect PRIVATE cookillm_io cookillm_core_cuda cookillm_warnings)
