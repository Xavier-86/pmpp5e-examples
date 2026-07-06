/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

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

    void print(string name) { printf("%s Time (ms): %f\n", name.c_str(), time[name]); }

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
