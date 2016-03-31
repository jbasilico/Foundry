/*
 * File:            SoftmaxFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.vector;

import gov.sandia.cognition.learning.function.scalar.ExponentialFunction;
import gov.sandia.cognition.math.matrix.DifferentiableVectorFunction;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorUtil;
import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the softmax function. Also known as the normalized exponential.
 * It is defined as taking an input vector x and producing a vector of the
 * same dimensionality y such that y_i = e^x_i / sum_j=1^n e^x_j. This is
 * often used to do multiclass classification. It can be seen as a
 * generalization of the logistic regression (sigmoid) to multiple classes.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class SoftmaxFunction
    extends AbstractCloneableSerializable
    implements DifferentiableVectorFunction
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
        final Vector output = input.transform(ExponentialFunction.INSTANCE);
        VectorUtil.divideBySumEquals(output);
        return output;
    }
    
    @Override
    public Matrix differentiate(
        final Vector input)
    {
        final int d = input.getDimensionality();
        final Vector y = this.evaluate(input);
        
        // First we compute the off-diaognal elements.
        final Matrix result = y.outerProduct(y);
        result.negativeEquals();
        
        // Now we re-compute the diagonal.
        for (int i = 0; i < d; i++)
        {
            final double yI = y.get(i);
            result.set(i, i, yI * (1.0 - yI));
        }
        
        return result;
    }
}
