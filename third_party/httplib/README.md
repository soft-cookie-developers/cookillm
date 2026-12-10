# cpp-httplib

The HTTP server under cookillm-serve.

Source: cpp-httplib 0.70.0 (https://github.com/yhirose/cpp-httplib), as llama.cpp commit
7c02357ab206c079d3aa1a7b58fb8319126ac7c4 vendors it in vendor/cpp-httplib. Copyright (c) 2026
Yuji Hirose. Licensed under the MIT License, copied here as LICENSE.

Copied unmodified: httplib.h and httplib.cpp. The library is built without TLS, with
llama-server's listen backlog and TCP_NODELAY (third_party/CMakeLists.txt).
