/*
 * File:            SoftConfidenceWeightedTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */
package gov.sandia.cognition.learning.algorithm.confidence;

import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.categorization.DefaultConfidenceWeightedBinaryCategorizer;
import gov.sandia.cognition.learning.function.categorization.LinearBinaryCategorizer;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.mtj.Vector2;
import gov.sandia.cognition.statistics.distribution.MultivariateGaussian;
import java.util.ArrayList;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link SoftConfidenceWeighted}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class SoftConfidenceWeightedTest
    extends Object
{
    
    /** Random number generator to use. */
    protected Random random = new Random(211);
    
    /**
     * Creates a new test.
     */
    public SoftConfidenceWeightedTest()
    {
        super();
    }

    /**
     * Test of constructors of class SoftConfidenceWeighted.
     */
    @Test
    public void testConstructors()
    {
        double c = SoftConfidenceWeighted.DEFAULT_C;
        double eta = SoftConfidenceWeighted.DEFAULT_ETA;
        SoftConfidenceWeighted instance = new SoftConfidenceWeighted.LinearSoftMargin();
        assertEquals(c, instance.getC(), 0.0);
        assertEquals(eta, instance.getEta(), 0.0);
        
        c = 12.2;
        eta = 0.999;
        instance = new SoftConfidenceWeighted.LinearSoftMargin(c, eta);
        assertEquals(c, instance.getC(), 0.0);
        assertEquals(eta, instance.getEta(), 0.0);
    }
    /**
     * Test of createInitialLearnedObject method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testCreateInitialLearnedObject()
    {
        SoftConfidenceWeighted instance = new SoftConfidenceWeighted.LinearSoftMargin();
        DefaultConfidenceWeightedBinaryCategorizer result = instance.createInitialLearnedObject();
        assertNotNull(result);
        assertNotSame(result, instance.createInitialLearnedObject());
    }

    /**
     * Test of update method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testUpdate()
    {
        SoftConfidenceWeighted instance = new SoftConfidenceWeighted.LinearSoftMargin();
        DefaultConfidenceWeightedBinaryCategorizer result = instance.createInitialLearnedObject();
        assertNull(result.getMean());
        assertNull(result.getCovariance());
        assertEquals(0.0, result.getBias(), 0.0);

        Vector input = new Vector2(2.0, 3.0);
        Boolean output = true;

        instance.update(result, DefaultInputOutputPair.create(input, output));
        assertEquals(output, result.evaluate(input));

        input = new Vector2(4.0, 4.0);
        output = true;
        instance.update(result, DefaultInputOutputPair.create(input, output));
        assertEquals(output, result.evaluate(input));

        input = new Vector2(1.0, 1.0);
        output = false;
        instance.update(result, DefaultInputOutputPair.create(input, output));
        assertEquals(output, result.evaluate(input));

        input = new Vector2(1.0, 1.0);
        output = false;
        instance.update(result, DefaultInputOutputPair.create(input, output));
        assertEquals(output, result.evaluate(input));

        input = new Vector2(2.0, 3.0);
        output = true;
        instance.update(result, DefaultInputOutputPair.create(input, output));
        assertEquals(output, result.evaluate(input));

        result = instance.createInitialLearnedObject();

        MultivariateGaussian positive = new MultivariateGaussian(2);
        positive.setMean(new Vector2(1.0, 1.0));
        positive.getCovariance().setElement(0, 0, 0.2);
        positive.getCovariance().setElement(1, 1, 2.0);

        MultivariateGaussian negative = new MultivariateGaussian(2);
        negative.setMean(new Vector2(-1.0, -1.0));
        negative.getCovariance().setElement(0, 0, 0.2);
        negative.getCovariance().setElement(1, 1, 2.0);

        int correct = 0;
        int count = 4000;
        for (int i = 0; i < count; i++)
        {
            output = random.nextBoolean();
            input = (output ? positive : negative).sample(random);

            double prediction = result.evaluateAsDouble(input);

            assertEquals(prediction >= 0.0, result.evaluateAsBernoulli(input).getP() >= 0.5);

            if (output == (prediction >= 0.0))
            {
                correct++;
            }
            
            instance.update(result, DefaultInputOutputPair.create(input, output));
        }
        double accuracy = (double) correct / count;
        System.out.println("Accuracy: " + accuracy);
        assertTrue(accuracy >= 0.98);
    }

    /**
     * Test learning a linearly separable example.
     */
    @Test
    public void testLearnSeparable()
    {
        System.out.println("testLearnSeparable");
        int d = 10;
        int trainCount = 1000;
        int testCount = 1000;
        LinearBinaryCategorizer real = new LinearBinaryCategorizer(
            VectorFactory.getDenseDefault().createUniformRandom(d, -1, +1, random), 0.0);

        ArrayList<InputOutputPair<Vector, Boolean>> trainData = 
            new ArrayList<>(trainCount);
        for (int i = 0; i < trainCount; i++)
        {
            Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                d, -1, +1, random);
            boolean output = real.evaluate(input);
            trainData.add(DefaultInputOutputPair.create(input, output));
        }

        ArrayList<InputOutputPair<Vector, Boolean>> testData =
            new ArrayList<>(testCount);
        for (int i = 0; i < testCount; i++)
        {
            Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                d, -1, +1, random);
            boolean actual = real.evaluate(input);
            testData.add(DefaultInputOutputPair.create(input, actual));
        }

        SoftConfidenceWeighted instance = new SoftConfidenceWeighted.LinearSoftMargin();
        DefaultConfidenceWeightedBinaryCategorizer learned = instance.createInitialLearnedObject();

        for (InputOutputPair<Vector, Boolean> example : trainData)
        {
            instance.update(learned, example);
        }

        int correctCount = 0;
        for (InputOutputPair<Vector, Boolean> example : testData)
        {
            boolean actual = example.getOutput();
            boolean predicted = learned.evaluate(example.getInput());
            if (actual == predicted)
            {
                correctCount++;
            }
        }
        double accuracy = (double) correctCount / testData.size();
        System.out.println("Accuracy: " + accuracy);
        assertTrue(accuracy >= 0.95);

        double cosine = learned.getMean().unitVector().cosine(real.getWeights().unitVector());
        System.out.println("Cosine: " + cosine);
        assertTrue(cosine >= 0.95);

    }

    
}
