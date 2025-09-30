
#include <cstdlib>
#include <random>
#include <cassert>
#include <cmath>
#include <vector>

std::vector<double> operator-(
        const std::vector<double>& lhs,
        const std::vector<double>& rhs) {
    assert(lhs.size() == rhs.size() && "Inconsistent vector sizes in operator-");
    std::vector<double> result(lhs.size());
    for (unsigned int i = 0; i < lhs.size(); i++)
        result[i] = lhs[i] - rhs[i];
    return result;
}

NeuralNetwork::NeuralNetwork() {
    weights1 = weight_init(2.0, HIDDEN_SIZE, INPUT_SIZE + 1);
    weights2 = weight_init(2.0, OUTPUT_SIZE, HIDDEN_SIZE + 1);
}

// Performs one training iteration using the data in images and labels
void NeuralNetwork::train(
        const unsigned int iterations,
        const Matrix<unsigned char>& images,
        const Matrix<unsigned char>& labels) {
    // The learning rate
    const double alpha = 1.5;

    for (unsigned int i = 0; i < iterations; ++i) {
      // Initialize the gradient matrices to 0
      Matrix<double> gradient_1(weights1.rows(), weights1.cols(), 0.0);
      Matrix<double> gradient_2(weights2.rows(), weights2.cols(), 0.0);
      double cost = 0.0;


      // Perform one step of gradient descent
      compute_gradients_and_cost(images, labels, gradient_1, gradient_2, cost);

      printf("Cost after %d iteration(s): %f\n", i+1, cost);

      weights1 = weights1 - gradient_1 * alpha;
      weights2 = weights2 - gradient_2 * alpha;
    }
}

std::vector<double> vectorize_label(unsigned char label) {
    std::vector<double> result(10, 0.0);
    result[(unsigned int)label] = 1.0;
    return result;
}

std::vector<double> log(const std::vector<double>& vec) {
    std::vector<double> result(vec.size());
    for (unsigned int i = 0; i < result.size(); ++i) {
        // Currently not checking for log(0) errors, but it seems fine
        result[i] = log(vec[i]);
    }
    return result;
}
// Calculates the current cost and uses backpropagation to compute the gradients
void NeuralNetwork::compute_gradients_and_cost(
        const Matrix<unsigned char>& images,
        const Matrix<unsigned char>& labels,
        Matrix<double>& gradient_1,
        Matrix<double>& gradient_2,
        double& cost) {
    // The number of examples
    unsigned int m = images.rows();
    // The regularization parameter
    const double lambda = 1.0;

    for (unsigned int i = 0; i < m; ++i) {
    // Вход + биас
    std::vector<double> first_layer(images[i].begin(), images[i].end());
    first_layer.insert(first_layer.begin(), 1.0);

    // Прямой проход: z = W * x, a = softsign(z)
    std::vector<double> z1 = weights1 * first_layer;
    std::vector<double> a1 = softsign(z1);
    a1.insert(a1.begin(), 1.0); // биас для скрытого слоя

    std::vector<double> z2 = weights2 * a1;
    std::vector<double> a2 = softsign(z2);

    // Метка
    const std::vector<double> y = vectorize_label(labels[i][0]);

    // Cross-entropy cost
    double example_cost = 0.0;
    for (size_t k = 0; k < OUTPUT_SIZE; ++k) {
        double a2_k = std::max(a2[k], 1e-15);
        double one_minus_a2_k = std::max(1.0 - a2[k], 1e-15);
        example_cost += -y[k] * log(a2_k) - (1 - y[k]) * log(one_minus_a2_k);
    }
    cost += example_cost / m;

    // Обратное распространение
    Matrix<double> d3(a2 - y); // ошибка выхода

    // Производная Softsign для скрытого слоя (без биаса!)
    std::vector<double> sig_prime_z1 = softsign_prime(z1); // размер HIDDEN_SIZE

    // d2_temp = W2^T * d3 → (HIDDEN_SIZE + 1) x 1
    Matrix<double> d2_temp = weights2.transpose() * d3;

    // Убираем градиент по биасу (первый элемент)
    std::vector<double> d2_vec(HIDDEN_SIZE);
    for (unsigned int j = 0; j < HIDDEN_SIZE; ++j) {
        d2_vec[j] = d2_temp[j + 1][0] * sig_prime_z1[j];
    }
    Matrix<double> d2(d2_vec);

    // Накопление градиентов
    gradient_2 += d3 * Matrix<double>(a1).transpose();
    gradient_1 += d2 * Matrix<double>(first_layer).transpose();
    }

    // Make copies of the weights matrices with the bias weights set to 0 so they're not regularized
    Matrix<double> temp_weights1(weights1);
    for (unsigned int i = 0; i < temp_weights1.rows(); ++i) {
      temp_weights1[i][0] = 0.0;
    }
    Matrix<double> temp_weights2(weights2);
    for (unsigned int i = 0; i < temp_weights2.rows(); ++i) {
      temp_weights2[i][0] = 0.0;
    }

    // Adjust the gradients
    gradient_1 = gradient_1 /((double)m) + temp_weights1*(lambda/m);
    gradient_2 = gradient_2 /((double)m) + temp_weights2*(lambda/m);

    // Regularize the cost
    double regularizationCost = 0.0;
    for (unsigned int i = 0; i < weights1.rows(); ++i) {
      // Don't regularize the bias terms
      for (unsigned int j = 1; j < weights1.cols(); ++j) {
        regularizationCost += weights1[i][j] * weights1[i][j];
      }
    }
    for (unsigned int i = 0; i < weights2.rows(); ++i) {
      // Don't regularize the bias terms
      for (unsigned int j = 1; j < weights2.cols(); ++j) {
        regularizationCost += weights2[i][j] * weights2[i][j];
      }
    }

    cost += lambda/(2*m) * regularizationCost;
}

inline std::vector<double> NeuralNetwork::feed_forward(
        const std::vector<double>& input,
        const Matrix<double>& weights) {
    return softsign(weights * input);
}

Matrix<double> NeuralNetwork::weight_init(double maxWeight, unsigned int rows, unsigned int cols){
    std::random_device rd;
    std::mt19937 e2(rd());
    std::uniform_real_distribution<> dist(-maxWeight, maxWeight);

    Matrix<double> weights(rows, cols);
    for (int i = 0; i < weights.rows(); i++)
        for (int j = 0; j < weights.cols(); j++)
	       weights[i][j] = dist(e2);

    return weights;
}

unsigned int NeuralNetwork::compute(const Example& e) {
    std::vector<double> first_layer(e.data, e.data + INPUT_SIZE);
    // The bias value
    first_layer.insert(first_layer.begin(), 1.0);
    std::vector<double> hidden_layer(HIDDEN_SIZE), last_layer(OUTPUT_SIZE);

    hidden_layer = feed_forward(first_layer, weights1);
    // The bias value
    hidden_layer.insert(hidden_layer.begin(), 1.0);
    last_layer = feed_forward(hidden_layer, weights2);

    unsigned int max_val_index = 0;
    for (int i = 1; i < 10; i++) {
	    if (last_layer[i] > last_layer[max_val_index])
	       max_val_index = i;
    }

    return max_val_index;
}

// TODO parallelize (now its really easy to valarray)
std::vector<double> NeuralNetwork::sigmoid(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (unsigned int i = 0; i < x.size(); i++)
        result[i] = 1 / (1 + exp(-x[i]));
    return result;
}

std::vector<double> NeuralNetwork::bent_identity(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (unsigned int i = 0; i < x.size(); i++)
        result[i] = (sqrt(pow(x[i], 2) + 1) - 1) / 2 + x[i];
    return result;
}

std::vector<double> NeuralNetwork::sigmoid_prime(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (unsigned int i = 0; i < result.size(); i++) {
        const double t = exp(x[i]);
        result[i] = t / ((1 + t) * (1 + t));
    }
    return result;
}

//My code
std::vector<double> NeuralNetwork::softsign(const std::vector<double>& x) {
    std::vector<double> result;
    for (double val : x) {
        result.push_back(val / (1.0 + std::abs(val)));
    }
    return result;
}

std::vector<double> NeuralNetwork::softsign_prime(const std::vector<double>& x) {
    std::vector<double> result;
    for (double val : x) {
        double abs_val = std::abs(val);
        double denom = 1.0 + abs_val;
        result.push_back(1.0 / (denom * denom));
    }
    return result;
}