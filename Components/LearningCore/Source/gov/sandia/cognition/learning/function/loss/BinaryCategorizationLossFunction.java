/*
 * File:            BinaryCategorizationLossFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

/**
 * Defines the functionality for a loss function that can be used for binary
 * categorization. The way it works is by taking in a prediction that is a
 * real number and then a label as a boolean.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public interface BinaryCategorizationLossFunction
{
    
    /**
     * Evaluates the prediction according to the actual label, which is a 
     * boolean.
     * 
     * @param prediction
     *      The predicted value, which comes from a model.
     * @param actual
     *      The actual label value.
     * @return 
     *      The loss between the prediction and actual value.
     */
    public double evaluate(
        final double prediction,
        final boolean actual);
    
    /**
     * Computes the derivative of the loss function with respect to the
     * prediction.
     * 
     * @param prediction
     *      The value of the prediction to take the derivative for.
     * @param actual
     *      The actual label value.
     * @return 
     *      The derivative of the loss function with respect to the prediction.
     */
    public double differentiate(
        final double prediction,
        final boolean actual);
    
}
