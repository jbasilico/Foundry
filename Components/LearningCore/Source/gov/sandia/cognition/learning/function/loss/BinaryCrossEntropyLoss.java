/*
 * File:            BinaryCrossEntropyLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the binary cross entropy loss function for binary categorization.
 * This is also known as the negative log-likelihood for logistic regression.
 * It is defines as l(z, y) = -(y log (z) + (1 - y) log (1 - z)). Here y is 
 * expected to be 1 or 0 for the positive and negative categories. Likewise,
 * z is expected to be between 0 and 1.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class BinaryCrossEntropyLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction, BinaryCategorizationLossFunction
{

    /** An instance of this class. */
    private static BinaryCrossEntropyLoss INSTANCE = new BinaryCrossEntropyLoss();
    
    /**
     * Creates a new {@link BinaryCrossEntropyLoss}.
     */
    public BinaryCrossEntropyLoss()
    {
        super();
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return -(actual * Math.log(prediction) + (1.0 - actual) * Math.log(1.0 - prediction));
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return (actual - prediction) / ((1.0 - prediction) * prediction);
    }

    @Override
    public double evaluate(
        final double prediction,
        final boolean actual)
    {
        return this.evaluate(prediction, actual ? 1.0 : 0.0);
    }

    @Override
    public double differentiate(
        final double prediction,
        final boolean actual)
    {
        return this.differentiate(prediction, actual ? 1.0 : 0.0);
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static BinaryCrossEntropyLoss getInstance()
    {
        return INSTANCE;
    }
    
}
