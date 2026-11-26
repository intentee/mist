# Project Context

mist is an inference engine for a closed set of models, replacing llama.cpp and paddler.

Its specs live in `.claude/rules/`. Every file states its kind in its front matter; `kind: spec` files are the source of truth for the engine's behaviour. A spec changes only when the user decides so; code never bends a spec to pass a test.
