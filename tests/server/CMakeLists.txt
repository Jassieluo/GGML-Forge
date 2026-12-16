forge_add_unit_test(
    TARGET test_server_protocols
    CTEST_NAME server.protocols
    SOURCES test_server_protocols.cpp
    LIBS forge-server-core
    LABELS server unit
)
