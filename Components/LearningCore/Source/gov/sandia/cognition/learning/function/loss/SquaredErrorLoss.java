/*
 * File:            SquaredErrorLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the loss function for squared error. It is used as an objective
 * in regression problems. It is defined as: l(z, y) = 0.5 * (z - y)^2.
 * 
 * @author  Justin Basilico
 * @since   3.4.4
 */
public class SquaredErrorLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{

    /** A singleton instance of this class. */
    private static SquaredErrorLoss INSTANCE = new SquaredErrorLoss();
    
    /**
     * Creates a new {@link SquaredErrorLoss}.
     */
    public SquaredErrorLoss()
    {
        super();
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        final double difference = prediction - actual;
        return 0.5 * difference * difference;
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return prediction - actual;
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static SquaredErrorLoss getInstance()
    {
        return INSTANCE;
    }
        
}
