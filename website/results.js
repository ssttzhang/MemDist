// MemDist, Table 1. Each entry gives Test SR (%), std, and GPU-hours.
// The average row reports the printed mean Test SR and total cost across benchmarks.
window.MD_RESULTS = {
  "9b": {
    "Base": {
      "alfworld": [37.81, 1.88, 0.0],
      "webshop": [25.38, 0.53, 0.0],
      "scienceworld": [0.33, 0.29, 0.0],
      "automationbench": [5.33, 0.58, 0.0],
      "average": [17.21, null, 0.0]
    },
    "MemP": {
      "alfworld": [52.49, 3.11, 8.8],
      "webshop": [29.05, 1.4, 11.1],
      "scienceworld": [11.33, 2.47, 18.6],
      "automationbench": [6.67, 1.15, 89.5],
      "average": [24.88, null, 128.0]
    },
    "MemRL": {
      "alfworld": [58.71, 2.62, 8.9],
      "webshop": [28.75, 1.06, 13.2],
      "scienceworld": [11.17, 0.29, 14.3],
      "automationbench": [9.33, 2.52, 97.9],
      "average": [26.99, null, 134.3]
    },
    "RFT": {
      "alfworld": [39.55, 1.49, 47.6],
      "webshop": [26.3, 1.91, 29.8],
      "scienceworld": [6.67, 0.29, 24.1],
      "automationbench": [8.0, 1.0, 37.9],
      "average": [20.13, null, 139.3]
    },
    "ReST-EM": {
      "alfworld": [47.51, 3.76, 252.0],
      "webshop": [24.16, 1.4, 165.3],
      "scienceworld": [39.0, 1.5, 108.3],
      "automationbench": [10.67, 0.58, 133.8],
      "average": [30.33, null, 659.4]
    },
    "PMD": {
      "alfworld": [63.68, 1.55, 27.9],
      "webshop": [50.15, 3.47, 8.2],
      "scienceworld": [5.83, 0.29, 13.7],
      "automationbench": [2.33, 2.31, 115.9],
      "average": [30.5, null, 165.7]
    },
    "GRPO": {
      "alfworld": [78.61, 1.14, 124.7],
      "webshop": [58.1, 2.12, 107.9],
      "scienceworld": [35.17, 0.29, 175.8],
      "automationbench": [8.67, 0.58, 414.5],
      "average": [45.14, null, 822.9]
    },
    "SEED": {
      "alfworld": [82.34, 0.86, 142.1],
      "webshop": [52.6, 2.31, 113.3],
      "scienceworld": [28.0, 0.0, 212.1],
      "automationbench": [8.33, 2.31, 577.1],
      "average": [42.82, null, 1044.6]
    },
    "MemDist": {
      "alfworld": [87.06, 3.37, 59.3],
      "webshop": [67.58, 1.4, 151.7],
      "scienceworld": [45.83, 1.26, 62.8],
      "automationbench": [11.67, 1.15, 135.1],
      "average": [53.04, null, 408.8]
    }
  },
  "moe": {
    "Base": {
      "alfworld": [51.74, 3.76, 0.0],
      "webshop": [24.77, 1.59, 0.0],
      "scienceworld": [3.5, 1.0, 0.0],
      "automationbench": [5.67, 1.15, 0.0],
      "average": [21.42, null, 0.0]
    },
    "MemP": {
      "alfworld": [72.64, 1.88, 13.3],
      "webshop": [44.95, 2.75, 8.9],
      "scienceworld": [21.0, 0.5, 24.1],
      "automationbench": [8.33, 0.58, 21.9],
      "average": [36.73, null, 68.1]
    },
    "MemRL": {
      "alfworld": [76.62, 0.86, 17.1],
      "webshop": [49.85, 1.91, 10.9],
      "scienceworld": [20.83, 1.61, 20.7],
      "automationbench": [13.0, 2.65, 42.4],
      "average": [40.07, null, 91.2]
    },
    "RFT": {
      "alfworld": [55.72, 3.11, 93.9],
      "webshop": [42.51, 2.12, 63.8],
      "scienceworld": [8.17, 1.04, 26.3],
      "automationbench": [7.0, 2.0, 35.6],
      "average": [28.35, null, 219.7]
    },
    "ReST-EM": {
      "alfworld": [65.17, 0.43, 492.5],
      "webshop": [45.57, 3.22, 361.3],
      "scienceworld": [49.83, 1.04, 212.3],
      "automationbench": [13.0, 2.65, 125.1],
      "average": [43.39, null, 1191.2]
    },
    "PMD": {
      "alfworld": [85.32, 1.55, 74.5],
      "webshop": [54.13, 2.43, 26.1],
      "scienceworld": [23.33, 0.76, 17.2],
      "automationbench": [2.33, 1.15, 187.5],
      "average": [41.28, null, 305.4]
    },
    "GRPO": {
      "alfworld": [86.57, 0.75, 237.9],
      "webshop": [62.69, 2.31, 323.4],
      "scienceworld": [37.67, 1.04, 270.1],
      "automationbench": [7.33, 0.58, 49.7],
      "average": [48.56, null, 881.0]
    },
    "SEED": {
      "alfworld": [89.8, 1.88, 291.7],
      "webshop": [57.8, 0.92, 235.1],
      "scienceworld": [20.67, 0.29, 461.1],
      "automationbench": [10.0, 1.73, 241.5],
      "average": [44.57, null, 1229.3]
    },
    "MemDist": {
      "alfworld": [92.29, 2.15, 126.6],
      "webshop": [60.24, 1.91, 62.8],
      "scienceworld": [61.0, 1.73, 63.5],
      "automationbench": [14.67, 1.53, 41.2],
      "average": [57.05, null, 294.1]
    }
  },
  "27b": {
    "Base": {
      "alfworld": [53.23, 1.14, 0.0],
      "webshop": [28.44, 1.59, 0.0],
      "scienceworld": [0.33, 0.29, 0.0],
      "automationbench": [16.67, 0.58, 0.0],
      "average": [24.67, null, 0.0]
    },
    "MemP": {
      "alfworld": [77.61, 0.75, 21.6],
      "webshop": [34.56, 2.12, 13.9],
      "scienceworld": [12.5, 0.87, 83.7],
      "automationbench": [21.0, 2.65, 100.4],
      "average": [36.42, null, 219.5]
    },
    "MemRL": {
      "alfworld": [80.1, 2.4, 34.4],
      "webshop": [40.67, 2.31, 27.2],
      "scienceworld": [22.33, 0.29, 94.3],
      "automationbench": [24.0, 2.65, 95.6],
      "average": [41.78, null, 251.5]
    },
    "RFT": {
      "alfworld": [56.72, 0.75, 151.2],
      "webshop": [30.28, 0.92, 75.1],
      "scienceworld": [7.5, 0.5, 56.9],
      "automationbench": [17.0, 3.0, 88.7],
      "average": [27.87, null, 371.9]
    },
    "ReST-EM": {
      "alfworld": [66.92, 3.83, 835.2],
      "webshop": [29.97, 4.34, 437.5],
      "scienceworld": [51.33, 1.53, 394.8],
      "automationbench": [15.67, 2.08, 181.0],
      "average": [40.97, null, 1848.6]
    },
    "PMD": {
      "alfworld": [87.31, 0.75, 80.0],
      "webshop": [51.99, 1.06, 30.2],
      "scienceworld": [47.33, 0.29, 192.4],
      "automationbench": [12.67, 3.51, 120.5],
      "average": [49.83, null, 423.0]
    },
    "GRPO": {
      "alfworld": [91.79, 1.49, 1216.5],
      "webshop": [58.1, 2.8, 630.7],
      "scienceworld": [35.33, 0.76, 650.8],
      "automationbench": [23.0, 1.0, 549.0],
      "average": [52.06, null, 3047.0]
    },
    "SEED": {
      "alfworld": [86.07, 1.14, 1263.1],
      "webshop": [50.46, 1.59, 600.0],
      "scienceworld": [58.67, 0.58, 524.0],
      "automationbench": [16.67, 2.52, 97.1],
      "average": [52.97, null, 2484.2]
    },
    "MemDist": {
      "alfworld": [90.8, 0.86, 295.4],
      "webshop": [64.53, 3.22, 156.0],
      "scienceworld": [68.67, 1.76, 158.8],
      "automationbench": [27.33, 2.08, 183.5],
      "average": [62.83, null, 793.6]
    }
  }
};
