/*
 * File:            SoftmaxFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2017 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.vector;

import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements a softmax function for the given input vector. The softmax for
 * the i-th element of vector x of dimensionality d is defined as:
 *   f(x_i) = e^x_i / \sum_{j=1}^{d} e^x_j.
 * This will make it so that each element in the output vector is positive and
 * sums to 1. This can be seen as the multiclass extension of the logistic
 * function for binary classification.
 * 
 * @author  Justin Basilico
 * @since   3.4.4
 */
public class SoftmaxFunction
    extends AbstractCloneableSerializable
    implements VectorFunction
{
    /**
     * Creates a new {@link SoftmaxFunction}.
     */
    public SoftmaxFunction()    
    {
        super();
    }
    
    @Override
    public Vector evaluate(
        final Vector input)
    {
        return softmax(input);
    }
    
    /**
     * Evaluates the softmax function on the given input and returns a new 
     * vector of the same dimensionality as the input with the softmax function
     * output in it.
     * 
     * @param   input
     *      The input vector.
     * @return 
     *      The output of the softmax.
     */
    public static Vector softmax(
        final Vector input)
    {
        final Vector result = input.clone();
        softmaxEquals(result);
        return result;
    }
    
    /**
     * Evaluates the softmax function on the given input vector in-place. That 
     * is, the vector is mutated and output values are written into the elements
     * of that vector.
     * 
     * @param input 
     *      The vector of inputs for the softmax. The output is written into
     *      the vector as a result of this function.
     */
    public static void softmaxEquals(
        final Vector input)
    {
        final double max = input.getMaxValue();
        input.transformEquals((x) -> Math.exp(x - max));
        input.scaleEquals(1.0 / input.sum());
    }

}
