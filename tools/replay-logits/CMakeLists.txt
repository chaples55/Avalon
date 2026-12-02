# llama-replay-logits executable (teacher-forced logits dumper for replay KL checks)

set(TARGET llama-replay-logits)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PUBLIC llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
