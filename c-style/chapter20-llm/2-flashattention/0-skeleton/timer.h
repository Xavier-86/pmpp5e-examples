#ifndef _TIMER_H_
#define _TIMER_H_

#include <cuda_runtime.h>
#include <sys/time.h>
#include <iostream>
#include <map>
#include <string>

using namespace std;

// ANSI color codes
#define RESET   "\033[0m"
#define RED     "\033[1;31m"
#define GREEN   "\033[1;32m"
#define DGREEN  "\033[0;32m"
#define YELLOW  "\033[1;33m"
#define BLUE    "\033[1;34m"
#define DBLUE   "\033[0;34m"
#define MAGENTA "\033[1;35m"
#define CYAN    "\033[1;36m"

struct Timer {

    map<string, cudaEvent_t> startTime;
    map<string, cudaEvent_t> stopTime;
    map<string, float>         time;

    void start(string name) {
        if(!time.count(name)) {
            cudaEventCreate(&startTime[name]); 
            cudaEventCreate(&stopTime[name]);
            time[name] = 0.0;
        }
        cudaEventRecord(startTime[name], 0);
    }

    void stop(string name) {
        cudaEventRecord(stopTime[name],0);
        cudaEventSynchronize(stopTime[name]);
        float part_time = 0.0;
        cudaEventElapsedTime(&part_time, startTime[name], stopTime[name]);
        time[name] += part_time;
    }

    void print(string name, unsigned int REP) { printf("%s Time (ms): %f\n", name.c_str(), time[name] / REP); }

    void print(string name, unsigned int REP, const char* color) { 
        printf("%s%s Time (ms): %f%s\n", color, name.c_str(), time[name] / REP, RESET); 
    }

    void release(string name){
        cudaEventDestroy(startTime[name]); 
        cudaEventDestroy(stopTime[name]);
    }
};

// Colored print utilities
inline void printSuccess(const char* msg) {
    printf("%s%s%s\n", GREEN, msg, RESET);
}

inline void printError(const char* msg) {
    printf("%s%s%s\n", RED, msg, RESET);
}

inline void printInfo(const char* msg) {
    printf("%s%s%s\n", CYAN, msg, RESET);
}

#endif
