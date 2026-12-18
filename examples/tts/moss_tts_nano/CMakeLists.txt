inference_add_example(tts-moss-tts-nano-example moss_tts_nano.cpp tts)
target_link_libraries(tts-moss-tts-nano-example PRIVATE forge_audio_io)
set_target_properties(tts-moss-tts-nano-example PROPERTIES OUTPUT_NAME moss-tts-nano)
