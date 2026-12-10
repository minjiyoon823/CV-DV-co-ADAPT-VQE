
def operator_costs():

    return {
        "Qubit X0": 1.0,
        "Qubit Y0": 1.0,
        "Qubit X1": 1.0,
        "Qubit Y1": 1.0,
        "CV displacement": 2.0,
        "CV squeezing": 3.0
    }


def calculate_scores(gradients, costs):

    scores = {}

    for name, gradient in gradients.items():
        scores[name] = abs(gradient) / costs[name]

    return scores
