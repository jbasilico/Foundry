/*
 * File:            RegressionLossFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

/**
 * Interface for a simple loss function for regression.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public interface RegressionLossFunction
{
    /**
     * Evaluates the loss of a given prediction compared to an actual value.
     * 
     * @param   prediction
     *      The predicted value.
     * @param   actual
     *      The actual value.
     * @return 
     *      The loss value between prediction and actual.
     */
    public double evaluate(
        final double prediction,
        final double actual);
    
    public double differentiate(
        final double prediction,
        final double actual);
}
