inference_add_example(tts-voxcpm2-example voxcpm2.cpp tts)
target_link_libraries(tts-voxcpm2-example PRIVATE forge_audio_io)
set_target_properties(tts-voxcpm2-example PROPERTIES OUTPUT_NAME voxcpm2)
