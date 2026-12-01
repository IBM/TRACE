MODEL_PATH ?= examples/BERT
MODEL ?= compile_model

all: run_trace

run_trace:
	rm -f $(MODEL_PATH)/debug/*
	# python $(MODEL_PATH)/$(MODEL).py
	# printf "n\nY\n\n4\n" | python $(MODEL_PATH)/$(MODEL).py
	printf "Y\n\nY\n\n4\n" | python $(MODEL_PATH)/$(MODEL).py
