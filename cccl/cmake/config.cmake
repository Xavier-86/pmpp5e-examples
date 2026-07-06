################################################################################################################################################################################################################################################
# CMAKE PACKAGE MANAGER
################################################################################################################################################################################################################################################

set(CPM_DOWNLOAD_VERSION 0.42.1)

set(CPM_DOWNLOAD_LOCATION "${CMAKE_SOURCE_DIR}/cmake/cpm/CPM.cmake")

if (NOT (EXISTS ${CPM_DOWNLOAD_LOCATION}))
    message(STATUS "Downloading CPM.cmake to ${CPM_DOWNLOAD_LOCATION}")
    file(DOWNLOAD https://github.com/TheLartians/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake
         ${CPM_DOWNLOAD_LOCATION}
         SHOW_PROGRESS
         STATUS DOWNLOAD_STATUS
    )
    if (NOT DOWNLOAD_STATUS)
        message(FATAL_ERROR "Failed to download CPM.cmake: ${DOWNLOAD_STATUS}")
    endif()
endif()

include(${CPM_DOWNLOAD_LOCATION})

#################################################################################################################################################################
# DEPENDENCIES
#################################################################################################################################################################

CPMAddPackage("gh:catchorg/Catch2@3.12.0")
CPMAddPackage("gh:NVIDIA/nvbench#main")

CPMAddPackage(
    NAME              CCCL
    GITHUB_REPOSITORY nvidia/cccl
    GIT_TAG           main # Fetches the latest commit of the main branch
)

#################################################################################################################################################################
# CONFIGURATION
#################################################################################################################################################################

if ("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    set(CMAKE_CXX_STANDARD 20)
else()
    set(CMAKE_CXX_STANDARD 17)
endif()
if (DEFINED CMAKE_CUDA_COMPILE_FEATURES AND "cuda_std_20" IN_LIST CMAKE_CUDA_COMPILE_FEATURES)
    set(CMAKE_CUDA_STANDARD 20)
else()
    set(CMAKE_CUDA_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED   ON)
set(CMAKE_CXX_EXTENSIONS          OFF)
set(CMAKE_CUDA_STANDARD_REQUIRED  ON)
set(CMAKE_CUDA_EXTENSIONS         OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Prefer CUDA Toolkit 13 if available, otherwise fall back to 12.
find_package(CUDAToolkit 13 QUIET)
if (NOT CUDAToolkit_FOUND)
    find_package(CUDAToolkit 12 REQUIRED)
endif()

# disable response files for clang/clangd compatibility
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(ENABLE_ASSERTIONS "CCCL_ENABLE_ASSERTIONS" 0)
add_compile_definitions($<$<BOOL:${ENABLE_ASSERTIONS}>:CCCL_ENABLE_ASSERTIONS>)
add_compile_options(-Wall -Wextra -Wno-sign-compare --extra-warnings)

# Add -G flag for CUDA device debugging in Debug mode
add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>)
