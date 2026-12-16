inference_add_example(tts-indextts-example indextts.cpp tts)
target_link_libraries(tts-indextts-example PRIVATE forge_audio_io)
set_target_properties(tts-indextts-example PROPERTIES OUTPUT_NAME indextts)
