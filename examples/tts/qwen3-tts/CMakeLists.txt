inference_add_example(tts-qwen3-tts-example qwen3-tts.cpp tts)
target_link_libraries(tts-qwen3-tts-example PRIVATE forge_audio_io)
set_target_properties(tts-qwen3-tts-example PROPERTIES OUTPUT_NAME qwen3-tts)
