inference_add_example(tts-fish-speech-example fish_speech.cpp tts)
target_link_libraries(tts-fish-speech-example PRIVATE domain_audio)
set_target_properties(tts-fish-speech-example PROPERTIES OUTPUT_NAME fish_speech)
