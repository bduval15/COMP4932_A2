#define _USE_MATH_DEFINES
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

using namespace std;
using namespace cv;

void printMatrix(const double mat[8][8]) {
    for (int i = 0; i < 8; ++i) {
        cout << "[ ";
        for (int j = 0; j < 8; ++j) {
            cout << setw(4) << (int)round(mat[i][j]) << " ";
        }
        cout << "]" << endl;
    }
}

double C(int val) { return (val == 0) ? (1.0 / sqrt(2.0)) : 1.0; }

int main() {
    // Silence OpenCV logs
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    // --- 1. WIKIPEDIA RLC ---
    double DC = -26;
    vector<pair<int, int>> ac_values = {
        {0, -3}, {1, -3}, {0, -2}, {0, -6}, {0, 2}, {0, -4}, {0, 1},
        {0, -3}, {0, 1}, {0, 1}, {0, 5}, {0, 1}, {0, 2}, {0, -1},
        {0, 1}, {0, -1},
        {0, 2}, {5, -1}, {0, -1}, {0, 0}
    };

    double vector_64[64] = {0};
    vector_64[0] = DC;
    int pos = 1;
    for (auto& p : ac_values) {
        if (p.first == 0 && p.second == 0) break;
        pos += p.first;
        if (pos < 64) vector_64[pos++] = p.second;
    }

    // --- 2. ZIG-ZAG RECONSTRUCTION ---
    int zz[64][2] = {
        {0,0}, {0,1}, {1,0}, {2,0}, {1,1}, {0,2}, {0,3}, {1,2},
        {2,1}, {3,0}, {4,0}, {3,1}, {2,2}, {1,3}, {0,4}, {0,5},
        {1,4}, {2,3}, {3,2}, {4,1}, {5,0}, {6,0}, {5,1}, {4,2},
        {3,3}, {2,4}, {1,5}, {0,6}, {0,7}, {1,6}, {2,5}, {3,4},
        {4,3}, {5,2}, {6,1}, {7,0}, {7,1}, {6,2}, {5,3}, {4,4},
        {3,5}, {2,6}, {1,7}, {2,7}, {3,6}, {4,5}, {5,4}, {6,3},
        {7,2}, {7,3}, {6,4}, {5,5}, {4,6}, {3,7}, {4,7}, {5,6},
        {6,5}, {7,4}, {7,5}, {6,6}, {5,7}, {6,7}, {7,6}, {7,7}
    };

    double F[8][8] = {0};
    for (int i = 0; i < 64; i++) {
        F[zz[i][0]][zz[i][1]] = vector_64[i];
    }

    // --- 3. QUANTIZATION ---
    double Q[8][8] = {
        {16, 11, 10, 16, 24, 40, 51, 61}, {12, 12, 14, 19, 26, 58, 60, 55},
        {14, 13, 16, 24, 40, 57, 69, 56}, {14, 17, 22, 29, 51, 87, 80, 62},
        {18, 22, 37, 56, 68, 109, 103, 77}, {24, 35, 55, 64, 81, 104, 113, 92},
        {49, 64, 78, 87, 103, 121, 120, 101}, {72, 92, 95, 98, 112, 100, 103, 99}
    };

    double dequant[8][8];
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++)
            dequant[r][c] = F[r][c] * Q[r][c];

    // --- 4. 2D IDCT ---
    double idct_res[8][8];
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            double sum = 0;
            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) {
                    sum += C(u) * C(v) * dequant[u][v] *
                           cos(((2 * i + 1) * u * M_PI) / 16.0) *
                           cos(((2 * j + 1) * v * M_PI) / 16.0);
                }
            }
            idct_res[i][j] = sum / 4.0;
        }
    }

    cout << "--- Step 4: Checkpoint Matrix ---" << endl;
    printMatrix(idct_res);

    // --- 5. SCALE +128 ---
    double final_px[8][8];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            final_px[i][j] = std::clamp((int)round(idct_res[i][j] + 128), 0, 255);

    cout << "\n--- Step 5: Final Reconstructed Matrix ---" << endl;
    printMatrix(final_px);

    // --- BONUS: Visual Display ---
    double orig_data[8][8] = {
        {52, 55, 61, 66, 70, 61, 64, 73}, {63, 59, 55, 90, 109, 85, 69, 72},
        {62, 59, 68, 113, 144, 104, 66, 73}, {63, 58, 71, 122, 154, 106, 70, 69},
        {67, 61, 68, 104, 126, 88, 68, 70}, {79, 65, 60, 70, 77, 68, 58, 75},
        {85, 71, 64, 59, 55, 61, 65, 83}, {87, 79, 69, 68, 65, 76, 78, 94}
    };

    Mat m_orig(8, 8, CV_8U), m_rec(8, 8, CV_8U);
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            m_orig.at<uchar>(i, j) = (uchar)orig_data[i][j];
            m_rec.at<uchar>(i, j) = (uchar)final_px[i][j];
        }
    }
    Mat d1, d2;
    resize(m_orig, d1, Size(256, 256), 0, 0, INTER_NEAREST);
    resize(m_rec, d2, Size(256, 256), 0, 0, INTER_NEAREST);
    imshow("Original (Sharp)", d1);
    imshow("Reconstructed (JPEG)", d2);
    waitKey(0);

    return 0;
}