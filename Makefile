CC = gcc
CFLAGS = -Wall -g -O0
LDLIBS = -ldcgm

all:
	$(CC) $(CPPFLAGS) $(CFLAGS) gssr-record.c gssr-record-tests.c $(LDFLAGS) $(LDLIBS) -o gssr-record

clean:
	rm gssr-record

clean-tests:
	-rm -rf report_4567 alt_report report_0
	-rm ./test-ubuntu.toml
	-rm -rf test-report-*
	-rm -rf dcgmproftester*
	-rm -rf fp*.results
	-rm -rf core_*

install-uv:
	curl --proto '=https' --tlsv1.2 -LsSf https://github.com/astral-sh/uv/releases/download/0.9.24/uv-installer.sh | sh
