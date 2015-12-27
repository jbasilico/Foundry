/*
 * File:            L2RegularizationCostFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.cost;

import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorizableEvaluator;
import gov.sandia.cognition.util.ArgumentChecker;

/**
 * Implements a cost function that is the L2 regularization of the weight
 * vector.
 *
 * @author  Justin Basilico
 * @version 3.4.2
 */
public class L2RegularizationCostFunction
    extends AbstractCostFunction<VectorizableEvaluator<?, ?>, Object>
    implements DifferentiableCostFunction<VectorizableEvaluator<?, ?>, Object>
{

    /** The default regularization weight is {@value}. */
    public static final double DEFAULT_REGULARIZATION_WEIGHT = 1.0;

    /** The weight for the regularization term. Typically referred to as lambda.
     *  Cannot be negative. */
    protected double regularizationWeight;

    /**
     * Creates a new, empty {@link L2RegularizationCostFunction}.
     */
    public L2RegularizationCostFunction()
    {
        this(DEFAULT_REGULARIZATION_WEIGHT);
    }

    /**
     * Creates a new {@link L2RegularizationCostFunction}.
     *
     * @param   regularizationWeight
     *      The regularization weight.
     */
    public L2RegularizationCostFunction(
        final double regularizationWeight)
    {
        super();
        
        this.setRegularizationWeight(regularizationWeight);
    }

    @Override
    public L2RegularizationCostFunction clone()
    {
        return (L2RegularizationCostFunction) super.clone();
    }

    @Override
    public double evaluateAsDouble(
        final VectorizableEvaluator<?, ?> target)
    {
        return 0.5 * this.regularizationWeight
                * target.convertToVector().norm2Squared();
    }

    @Override
    public double computeCost(
        final VectorizableEvaluator<?, ?> function)
    {
        return this.evaluateAsDouble(function);
    }

    @Override
    public Vector computeParameterGradient(
        final VectorizableEvaluator<?, ?> function)
    {
        return function.convertToVector().scale(this.regularizationWeight);
    }

    /**
     * Gets the regularization weight.
     * 
     * @return 
     *      The regularization weight. Cannot be negative.
     */
    public double getRegularizationWeight()
    {
        return this.regularizationWeight;
    }

    /**
     * Sets the regularization weight.
     * 
     * @param   regularizationWeight 
     *      The regularization weight. Cannot be negative.
     */
    public void setRegularizationWeight(
        final double regularizationWeight)
    {
        ArgumentChecker.assertIsNonNegative("regularizationWeight", regularizationWeight);
        this.regularizationWeight = regularizationWeight;
    }

}