/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.function.loss;

import static org.junit.Assert.assertEquals;

/**
 *
 * @author justin
 */
public class LossTestUtil
{
    
    public static void checkPredictionGradient(
        final RegressionLossFunction function,
        final double prediction,
        final double actual,
        final double epsilon,
        final double effectiveZero)
    {
        final double y1 = function.evaluate(prediction + epsilon, actual);
        final double y2 = function.evaluate(prediction - epsilon, actual);
        final double expected = (y1 - y2) / (2.0 * epsilon);
        final double derivative = function.differentiate(prediction, actual);
        assertEquals(expected, derivative, effectiveZero);
    }
    
    public static void checkPredictionGradient(
        final BinaryCategorizationLossFunction function,
        final double prediction,
        final boolean actual,
        final double epsilon,
        final double effectiveZero)
    {
        final double y1 = function.evaluate(prediction + epsilon, actual);
        final double y2 = function.evaluate(prediction - epsilon, actual);
        final double expected = (y1 - y2) / (2.0 * epsilon);
        final double derivative = function.differentiate(prediction, actual);
        assertEquals(expected, derivative, effectiveZero);
    }
}
