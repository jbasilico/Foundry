/*
 * File:            SigmoidLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the sigmoid loss function for binary categorization. It is
 * defined as l(z, y) = 1 - 1/(1 + e^(-zy)). Here y is expected to be +1 or -1
 * for positive and negative classes. It is similar to a smoothed version of
 * the hinge loss.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 * @see     HingeLoss
 */
public class SigmoidLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction, BinaryCategorizationLossFunction
{
    
    /** A singleton instance of this class. */
    private static final SigmoidLoss INSTANCE = new SigmoidLoss();
    
    /**
     * Creates a new {@link SigmoidLoss}.
     */
    public SigmoidLoss()
    {
        super();
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return SigmoidFunction.logistic(-prediction * actual);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        // Use both tails directly to avoid subtracting from one.
        final double margin = prediction * actual;
        return -actual * SigmoidFunction.logistic(margin)
            * SigmoidFunction.logistic(-margin);
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final boolean actual)
    {
        return this.evaluate(prediction, actual ? 1.0 : -1.0);
    }

    @Override
    public double differentiate(
        final double prediction,
        final boolean actual)
    {
        return this.differentiate(prediction, actual ? 1.0 : -1.0);
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static SigmoidLoss getInstance()
    {
        return INSTANCE;
    }
    
}
