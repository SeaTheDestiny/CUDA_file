CXX = nvcc
CXXFLAGS = -arch=sm_80 -O3 -std=c++14
CXXFLAGS_PROF = -arch=sm_80 -O3 -std=c++14 -lineinfo
TARGET = test_flashatten
PROF_TARGET = profile_launcher
DECODE_TARGET = test_flash_decode
SRC = test_flashatten.cu
PROF_SRC = profile_launcher.cu
DECODE_SRC = test_flash_decode.cu

all: $(TARGET) $(DECODE_TARGET)

$(TARGET): $(SRC) flashatten.cu
	$(CXX) $(CXXFLAGS) -o $@ $<

$(DECODE_TARGET): $(DECODE_SRC) flash_decode.cu
	$(CXX) $(CXXFLAGS) -o $@ $<

prof: $(PROF_TARGET)

$(PROF_TARGET): $(PROF_SRC) flashatten.cu
	$(CXX) $(CXXFLAGS_PROF) -o $@ $<

clean:
	rm -f $(TARGET) $(PROF_TARGET) $(DECODE_TARGET) results.csv results_decode.csv bench_time.png speedup.png speedup_opt.png throughput.png *.ncu-rep *.nsys-rep

run: $(TARGET)
	./$(TARGET)

run_decode: $(DECODE_TARGET)
	./$(DECODE_TARGET)

decode: $(DECODE_TARGET)

plot:
	python3 plot_results.py

all_run: $(TARGET)
	./$(TARGET)
	python3 plot_results.py

.PHONY: all clean run run_decode decode plot all_run prof
