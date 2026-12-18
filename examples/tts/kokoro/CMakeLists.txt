inference_add_example(tts-kokoro-example kokoro.cpp tts)
target_link_libraries(tts-kokoro-example PRIVATE forge_audio_io)
set_target_properties(tts-kokoro-example PROPERTIES OUTPUT_NAME kokoro)
