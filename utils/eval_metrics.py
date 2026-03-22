import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def multiclass_acc(preds, truths):
    """
    Compute the multiclass accuracy w.r.t. groundtruth

    :param preds: Float array representing the predictions, dimension (N,)
    :param truths: Float/int array representing the groundtruth classes, dimension (N,)
    :return: Classification accuracy
    """
    return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))


def eval_mosei_senti(results, truths, exclude_zero=False):
    test_preds = results.reshape(-1)
    test_truth = truths.reshape(-1)

    non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0 or (not exclude_zero)])

    test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
    test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
    test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
    test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)

    mae = np.mean(np.absolute(test_preds - test_truth))  # Average L1 distance between preds and truths
    corr = np.corrcoef(test_preds + 1e-4, test_truth + 1e-4)[0][1]
    mult_a7 = multiclass_acc(test_preds_a7, test_truth_a7)
    mult_a5 = multiclass_acc(test_preds_a5, test_truth_a5)
    non_zeros_binary_truth = (test_truth[non_zeros] > 0)
    non_zeros_binary_preds = (test_preds[non_zeros] > 0)
    non_zeros_f_score = f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average='weighted')
    non_zeros_acc2 = accuracy_score(non_zeros_binary_truth, non_zeros_binary_preds)

    binary_truth = (test_truth >= 0)
    binary_preds = (test_preds >= 0)
    f_score = f1_score(binary_truth, binary_preds, average='weighted')
    acc2 = accuracy_score(binary_truth, binary_preds)

    return {
        "MAE": mae,
        "Correlation Coefficient": corr,
        "mult_acc_7": mult_a7,
        "mult_acc_5": mult_a5,
        "Non0 Accuracy": non_zeros_acc2,
        "Non0 F1 score": non_zeros_f_score,
        "Has0 Accuracy": acc2,
        "Has0 F1 score": f_score,
    }


def eval_iemocap(results, truths):
    test_preds = results.reshape(-1, 4)
    test_truth = truths.reshape(-1)

    test_preds_i = np.argmax(test_preds, axis=1)
    test_truth_i = test_truth
    f1 = f1_score(test_truth_i, test_preds_i, average='weighted')
    acc = accuracy_score(test_truth_i, test_preds_i)
    return {
        "F1 score": f1,
        "Accuracy": acc
    }


def eval_sims(y_pred, y_true):
    test_preds = y_pred.reshape(-1)
    test_truth = y_true.reshape(-1)
    test_preds = np.clip(test_preds, a_min=-1., a_max=1.)
    test_truth = np.clip(test_truth, a_min=-1., a_max=1.)

    # two classes{[-1.0, 0.0], (0.0, 1.0]}
    ms_2 = [-1.01, 0.0, 1.01]
    test_preds_a2 = test_preds.copy()
    test_truth_a2 = test_truth.copy()
    for i in range(2):
        test_preds_a2[np.logical_and(test_preds > ms_2[i], test_preds <= ms_2[i + 1])] = i
    for i in range(2):
        test_truth_a2[np.logical_and(test_truth > ms_2[i], test_truth <= ms_2[i + 1])] = i

    # three classes{[-1.0, -0.1], (-0.1, 0.1], (0.1, 1.0]}
    ms_3 = [-1.01, -0.1, 0.1, 1.01]
    test_preds_a3 = test_preds.copy()
    test_truth_a3 = test_truth.copy()
    for i in range(3):
        test_preds_a3[np.logical_and(test_preds > ms_3[i], test_preds <= ms_3[i + 1])] = i
    for i in range(3):
        test_truth_a3[np.logical_and(test_truth > ms_3[i], test_truth <= ms_3[i + 1])] = i

    # five classes{[-1.0, -0.7], (-0.7, -0.1], (-0.1, 0.1], (0.1, 0.7], (0.7, 1.0]}
    ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
    test_preds_a5 = test_preds.copy()
    test_truth_a5 = test_truth.copy()
    for i in range(5):
        test_preds_a5[np.logical_and(test_preds > ms_5[i], test_preds <= ms_5[i + 1])] = i
    for i in range(5):
        test_truth_a5[np.logical_and(test_truth > ms_5[i], test_truth <= ms_5[i + 1])] = i

    mae = np.mean(np.absolute(test_preds - test_truth)).astype(
        np.float64)  # Average L1 distance between preds and truths
    corr = np.corrcoef(test_preds, test_truth)[0][1]
    mult_a2 = multiclass_acc(test_preds_a2, test_truth_a2)
    mult_a3 = multiclass_acc(test_preds_a3, test_truth_a3)
    mult_a5 = multiclass_acc(test_preds_a5, test_truth_a5)
    f_score = f1_score(test_truth_a2, test_preds_a2, average='weighted')

    return {
        "MAE": mae,
        "Correlation Coefficient": corr,
        "mult_acc_5": mult_a5,
        "mult_acc_3": mult_a3,
        "mult_acc_2": mult_a2,
        "F1 score": f_score,
    }


def compute_metrics(p, data_name='iemocap'):
    """Calculate classification metrics"""

    preds = p.predictions[-1]
    labels = p.label_ids

    data_name = data_name.lower()
    if data_name in ['mosi', 'mosei']:
        results = eval_mosei_senti(preds, labels, exclude_zero=True)
    elif data_name in ['iemocap']:
        results = eval_iemocap(preds, labels)
    elif data_name in ['sims', 'simsv2']:
        results = eval_sims(preds, labels)  # , exclude_zero=False)

    return results
